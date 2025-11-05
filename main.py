"""
FastAPI-based BGE Reranker Service
Optimized for BGE-reranker-large with batching and caching
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import asyncio
from contextlib import asynccontextmanager
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
import os

# Global instances
model = None
tokenizer = None
inference_queue = None


class RerankerModel:
    """BGE Reranker model wrapper"""
    
    def __init__(self, model_path: str = "models/bge_reranker_large", device: str = "auto"):
        """
        Initialize BGE reranker model
        
        Args:
            model_path: HuggingFace model ID or local path
            device: Device to use (cpu, cuda, or auto)
        """
        print(f"🔄 Loading BGE Reranker from {model_path}...")
        
        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded on {self.device}")
    
    def rerank_batch(self, pairs: List[tuple[str, str]]) -> List[float]:
        """
        Rerank a batch of query-document pairs
        
        Args:
            pairs: List of (query, document) tuples
            
        Returns:
            List of relevance scores
        """
        # Prepare inputs
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = outputs.logits.squeeze(-1).cpu().tolist()
        
        # Handle single item case
        if isinstance(scores, float):
            scores = [scores]
        
        return scores


@dataclass
class RerankRequest:
    """Single rerank request"""
    query: str
    documents: List[str]
    return_documents: bool
    future: asyncio.Future
    submitted_at: float = field(default_factory=time.time)
    
    def cache_key(self) -> str:
        """Generate cache key"""
        data = {
            "query": self.query,
            "documents": self.documents
        }
        return hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()


class InferenceQueue:
    """Manages inference with batching and caching"""
    
    def __init__(self, model: RerankerModel, batch_size: int = 32, wait_time: float = 0.05, cache_ttl: int = 3600):
        """
        Args:
            model: RerankerModel instance
            batch_size: Maximum number of query-doc pairs per batch
            wait_time: Time to wait for batching (seconds)
            cache_ttl: Cache time-to-live (seconds)
        """
        self.model = model
        self.batch_size = batch_size
        self.wait_time = wait_time
        self.cache_ttl = cache_ttl
        
        self.queue: asyncio.Queue = asyncio.Queue()
        self.cache: Dict[str, tuple[List[Dict[str, Any]], float]] = {}
        
        # Statistics
        self.stats = {
            "total_requests": 0,
            "total_pairs_processed": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "batches_processed": 0,
            "avg_batch_size": 0.0
        }
        
        self.running = True
    
    async def submit_request(
        self,
        query: str,
        documents: List[str],
        return_documents: bool = True
    ) -> List[Dict[str, Any]]:
        """Submit a rerank request"""
        self.stats["total_requests"] += 1
        
        # Create request
        future = asyncio.Future()
        request = RerankRequest(
            query=query,
            documents=documents,
            return_documents=return_documents,
            future=future
        )
        
        # Check cache
        cache_key = request.cache_key()
        cached_result = self._get_from_cache(cache_key)
        
        if cached_result is not None:
            self.stats["cache_hits"] += 1
            return cached_result
        
        self.stats["cache_misses"] += 1
        
        # Add to queue
        await self.queue.put(request)
        
        # Wait for result
        result = await future
        return result
    
    def _get_from_cache(self, cache_key: str) -> Optional[List[Dict[str, Any]]]:
        """Get result from cache if valid"""
        if cache_key in self.cache:
            result, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                return result
            else:
                del self.cache[cache_key]
        return None
    
    def _add_to_cache(self, cache_key: str, result: List[Dict[str, Any]]):
        """Add result to cache"""
        self.cache[cache_key] = (result, time.time())
    
    async def process_queue(self):
        """Main queue processing loop"""
        print("🔄 Starting inference queue processor...")
        
        while self.running:
            if not self.queue.empty():
                await self._process_batch()
            else:
                await asyncio.sleep(0.01)
    
    async def _process_batch(self):
        """Collect and process a batch of requests"""
        batch: List[RerankRequest] = []
        deadline = time.time() + self.wait_time
        total_pairs = 0
        
        # Collect requests until batch_size pairs or deadline
        while total_pairs < self.batch_size and time.time() < deadline:
            try:
                request = await asyncio.wait_for(
                    self.queue.get(),
                    timeout=max(0.01, deadline - time.time())
                )
                batch.append(request)
                total_pairs += len(request.documents)
            except asyncio.TimeoutError:
                break
        
        if not batch:
            return
        
        try:
            # Prepare all pairs
            all_pairs = []
            request_boundaries = [0]
            
            for request in batch:
                for doc in request.documents:
                    all_pairs.append((request.query, doc))
                request_boundaries.append(len(all_pairs))
            
            # Run inference
            start_time = time.time()
            scores = await asyncio.to_thread(
                self.model.rerank_batch,
                all_pairs
            )
            processing_time = time.time() - start_time
            
            # Update stats
            self.stats["batches_processed"] += 1
            self.stats["total_pairs_processed"] += len(all_pairs)
            self.stats["avg_batch_size"] = (
                self.stats["total_pairs_processed"] / self.stats["batches_processed"]
            )
            
            # Split scores and prepare results
            for i, request in enumerate(batch):
                start_idx = request_boundaries[i]
                end_idx = request_boundaries[i + 1]
                request_scores = scores[start_idx:end_idx]
                
                # Create results
                results = []
                for idx, (doc, score) in enumerate(zip(request.documents, request_scores)):
                    result = {
                        "index": idx,
                        "relevance_score": float(score)
                    }
                    if request.return_documents:
                        result["document"] = doc
                    results.append(result)
                
                # Sort by relevance score (descending)
                results.sort(key=lambda x: x["relevance_score"], reverse=True)
                
                # Cache and return
                cache_key = request.cache_key()
                self._add_to_cache(cache_key, results)
                
                if not request.future.done():
                    request.future.set_result(results)
                    
        except Exception as e:
            # Propagate error to all futures
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(e)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        cache_hit_rate = (
            self.stats["cache_hits"] / max(1, self.stats["total_requests"])
        ) * 100
        
        return {
            **self.stats,
            "cache_hit_rate": f"{cache_hit_rate:.2f}%",
            "cache_size": len(self.cache),
            "queue_size": self.queue.qsize()
        }
    
    def clear_cache(self) -> int:
        """Clear cache"""
        count = len(self.cache)
        self.cache.clear()
        return count
    
    async def stop(self):
        """Stop processor"""
        self.running = False
        print("⏹️  Inference queue stopped")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global model, tokenizer, inference_queue
    
    # Startup
    print("🚀 Starting BGE Reranker Service...")
    
    # Get model path from environment or use default
    model_path = os.getenv("MODEL_PATH", "./models/bge_reranker_large")
    device = os.getenv("DEVICE", "auto")
    batch_size = int(os.getenv("BATCH_SIZE", "32"))
    
    # Initialize model
    reranker = RerankerModel(model_path=model_path, device=device)
    
    # Initialize queue
    inference_queue = InferenceQueue(
        model=reranker,
        batch_size=batch_size,
        wait_time=0.05
    )
    
    # Start queue processor
    asyncio.create_task(inference_queue.process_queue())
    
    print("✅ Service ready!")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down...")
    await inference_queue.stop()


app = FastAPI(
    title="BGE Reranker API",
    description="High-performance reranking service using BGE-reranker-large",
    version="1.0.0",
    lifespan=lifespan
)


# Request/Response Models
class RerankAPIRequest(BaseModel):
    query: str = Field(..., description="Search query")
    documents: List[str] = Field(..., description="List of documents to rerank")
    return_documents: bool = Field(default=True, description="Include documents in response")


class RerankResult(BaseModel):
    index: int = Field(..., description="Original index of the document")
    relevance_score: float = Field(..., description="Relevance score")
    document: Optional[str] = Field(None, description="Document text (if return_documents=true)")


class RerankResponse(BaseModel):
    results: List[RerankResult]
    query: str
    processing_time: float


# API Endpoints
@app.get("/")
async def root():
    """Health check"""
    return {
        "status": "running",
        "service": "BGE Reranker API",
        "model": "BAAI/bge-reranker-large"
    }


@app.post("/rerank", response_model=RerankResponse)
async def rerank(request: RerankAPIRequest):
    """
    Rerank documents based on relevance to query
    
    Returns documents sorted by relevance score (highest first)
    """
    if not request.documents:
        raise HTTPException(status_code=400, detail="Documents list cannot be empty")
    
    if len(request.documents) > 1000:
        raise HTTPException(status_code=400, detail="Maximum 1000 documents per request")
    
    try:
        start_time = time.time()
        
        results = await inference_queue.submit_request(
            query=request.query,
            documents=request.documents,
            return_documents=request.return_documents
        )
        
        processing_time = time.time() - start_time
        
        return RerankResponse(
            results=results,
            query=request.query,
            processing_time=processing_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranking failed: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get service statistics"""
    return inference_queue.get_stats()


@app.post("/cache/clear")
async def clear_cache():
    """Clear the inference cache"""
    cleared = inference_queue.clear_cache()
    return {"message": "Cache cleared", "entries_removed": cleared}


@app.get("/health")
async def health_check():
    """Detailed health check"""
    stats = inference_queue.get_stats()
    return {
        "status": "healthy",
        "model_device": inference_queue.model.device,
        "queue_size": stats["queue_size"],
        "cache_size": stats["cache_size"],
        "total_requests_processed": stats["total_requests"]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        reload=False
    )