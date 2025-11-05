# BGE Reranker API Documentation

A high-performance FastAPI service for semantic reranking using the BGE-reranker-large model from BAAI.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Running the Service](#running-the-service)
6. [API Endpoints](#api-endpoints)
7. [Usage Examples](#usage-examples)
8. [Performance Optimization](#performance-optimization)
9. [Troubleshooting](#troubleshooting)

---

## Overview

This API provides a production-ready reranking service that:
- Uses BGE-reranker-large model for high-quality semantic reranking
- Implements intelligent request batching for optimal throughput
- Includes LRU caching to speed up repeated queries
- Supports both CPU and GPU inference
- Handles concurrent requests efficiently

**What is Reranking?**
Reranking takes a list of documents retrieved by a search system and re-orders them based on semantic relevance to a query, improving search result quality.

---

## Features

✅ **Automatic Batching**: Groups multiple requests together for efficient GPU utilization  
✅ **Smart Caching**: Caches results to avoid redundant computations  
✅ **High Concurrency**: Handles multiple simultaneous requests  
✅ **GPU Support**: Automatically uses GPU if available  
✅ **Monitoring**: Built-in statistics and health check endpoints  
✅ **Production Ready**: Proper error handling and logging  

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, but recommended)

### Step 1: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install fastapi uvicorn torch transformers
```

### Step 2: Download the Code

Save the provided `main.py` file to your project directory.

### Step 3: Download the Model

The model will be automatically downloaded on first run. To pre-download:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_path = "BAAI/bge-reranker-large"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
```

This downloads ~1.4GB and caches it locally (typically in `~/.cache/huggingface/`).

---

## Configuration

### Environment Variables

Configure the service using environment variables:

```bash
# Model configuration
export MODEL_PATH="BAAI/bge-reranker-large"  # Or local path
export DEVICE="auto"  # Options: auto, cuda, cpu
export BATCH_SIZE="32"  # Max pairs per batch

# Server configuration
export HOST="0.0.0.0"
export PORT="8000"
```

### Advanced Configuration

Edit these parameters in `main.py`:

```python
inference_queue = InferenceQueue(
    model=reranker,
    batch_size=32,        # Max pairs per batch
    wait_time=0.05,       # Seconds to wait for batching
    cache_ttl=3600        # Cache TTL in seconds
)
```

**Tuning Tips:**
- **batch_size**: Increase for GPU (32-64), decrease for CPU (4-8)
- **wait_time**: Lower for single requests (0.01), higher for high load (0.1)
- **cache_ttl**: Longer for stable data (3600s), shorter for dynamic data (300s)

---

## Running the Service

### Basic Start

```bash
python main.py
```

### Production Start (with Uvicorn)

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

**Important**: Use only 1 worker to share model memory efficiently.

### Docker Deployment (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.9

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

ENV MODEL_PATH="BAAI/bge-reranker-large"
ENV DEVICE="auto"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t bge-reranker .
docker run -p 8000:8000 bge-reranker
```

---

## API Endpoints

### 1. **POST /rerank**

Main reranking endpoint.

**Request Body:**
```json
{
  "query": "What is machine learning?",
  "documents": [
    "Machine learning is a subset of artificial intelligence...",
    "Python is a programming language...",
    "Deep learning uses neural networks..."
  ],
  "return_documents": true
}
```

**Response:**
```json
{
  "results": [
    {
      "index": 0,
      "relevance_score": 0.9876,
      "document": "Machine learning is a subset of artificial intelligence..."
    },
    {
      "index": 2,
      "relevance_score": 0.8543,
      "document": "Deep learning uses neural networks..."
    },
    {
      "index": 1,
      "relevance_score": 0.2341,
      "document": "Python is a programming language..."
    }
  ],
  "query": "What is machine learning?",
  "processing_time": 0.045
}
```

**Parameters:**
- `query` (string, required): Search query
- `documents` (array, required): List of documents to rerank (max 1000)
- `return_documents` (boolean, optional): Include document text in response (default: true)

### 2. **GET /**

Health check endpoint.

**Response:**
```json
{
  "status": "running",
  "service": "BGE Reranker API",
  "model": "BAAI/bge-reranker-large"
}
```

### 3. **GET /health**

Detailed health check.

**Response:**
```json
{
  "status": "healthy",
  "model_device": "cuda",
  "queue_size": 0,
  "cache_size": 45,
  "total_requests_processed": 1234
}
```

### 4. **GET /stats**

Service statistics.

**Response:**
```json
{
  "total_requests": 1234,
  "total_pairs_processed": 15678,
  "cache_hits": 234,
  "cache_misses": 1000,
  "batches_processed": 156,
  "avg_batch_size": 100.5,
  "cache_hit_rate": "18.95%",
  "cache_size": 45,
  "queue_size": 0
}
```

### 5. **POST /cache/clear**

Clear the inference cache.

**Response:**
```json
{
  "message": "Cache cleared",
  "entries_removed": 45
}
```

---

## Usage Examples

### Python Client

```python
import requests

API_URL = "http://localhost:8000"

def rerank_documents(query, documents):
    response = requests.post(
        f"{API_URL}/rerank",
        json={
            "query": query,
            "documents": documents,
            "return_documents": True
        }
    )
    return response.json()

# Example usage
query = "best Italian restaurants"
documents = [
    "Pizza Napoli serves authentic Italian cuisine in downtown.",
    "Sushi Palace offers fresh Japanese food daily.",
    "Trattoria Roma has award-winning pasta dishes.",
]

result = rerank_documents(query, documents)

for item in result["results"]:
    print(f"Score: {item['relevance_score']:.4f} - {item['document'][:50]}...")
```

### cURL

```bash
curl -X POST "http://localhost:8000/rerank" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "python programming",
    "documents": [
      "Python is a high-level programming language",
      "Java is used for enterprise applications",
      "JavaScript runs in web browsers"
    ]
  }'
```

### JavaScript/Node.js

```javascript
async function rerank(query, documents) {
  const response = await fetch('http://localhost:8000/rerank', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query: query,
      documents: documents,
      return_documents: true
    })
  });
  
  return await response.json();
}

// Usage
const result = await rerank(
  "machine learning algorithms",
  [
    "Neural networks are used in deep learning",
    "Decision trees are a simple ML algorithm",
    "Cars need regular maintenance"
  ]
);

console.log(result);
```

---

## Performance Optimization

### Hardware Recommendations

| Setup | Documents/Request | Expected Latency |
|-------|------------------|------------------|
| CPU (4 cores) | 10 | ~200ms |
| CPU (16 cores) | 50 | ~500ms |
| GPU (RTX 3090) | 100 | ~100ms |
| GPU (A100) | 200 | ~150ms |

### Optimization Tips

1. **Use GPU**: ~10x faster than CPU
   ```bash
   export DEVICE="cuda"
   ```

2. **Tune Batch Size**:
   - GPU: Set batch_size=32-64
   - CPU: Set batch_size=4-8

3. **Enable Caching**: Automatically enabled, cache_ttl=3600s

4. **Concurrent Requests**: API handles naturally, no special config needed

5. **Reduce Document Length**: Pre-truncate documents to 512 tokens

### Load Testing

```bash
# Install Apache Bench
sudo apt-get install apache2-utils

# Test endpoint (10000 requests, 100 concurrent)
ab -n 10000 -c 100 -p request.json -T application/json \
  http://localhost:8000/rerank
```

---

## Troubleshooting

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size
```python
batch_size=16  # or lower
```

### Issue: Model download is slow

**Solution**: Pre-download model
```bash
python -c "from transformers import AutoModelForSequenceClassification; \
AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-large')"
```

### Issue: High latency with CPU

**Solution**: 
1. Reduce batch size to 4-8
2. Use smaller model variant (bge-reranker-base)
3. Consider GPU deployment

### Issue: Cache not working

**Check**: Statistics endpoint
```bash
curl http://localhost:8000/stats
```
Look for cache_hit_rate. If 0%, queries may be slightly different (whitespace, etc.)

### Issue: Port already in use

**Solution**: Change port
```bash
uvicorn main:app --port 8001
```

---

## API Documentation

Once running, visit:
- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Best Practices

1. ✅ **Batch Requests**: Send multiple documents per request for efficiency
2. ✅ **Use GPU**: Significant performance improvement
3. ✅ **Monitor Stats**: Regularly check `/stats` endpoint
4. ✅ **Set Limits**: API limits to 1000 docs/request (adjust if needed)
5. ✅ **Error Handling**: Always handle API errors in client code
6. ✅ **Cache Usage**: Identical queries are cached automatically

---

## Support

For issues with:
- **This API**: Check logs and `/health` endpoint
- **BGE Model**: Visit [HuggingFace Model Page](https://huggingface.co/BAAI/bge-reranker-large)
- **Transformers Library**: See [HuggingFace Docs](https://huggingface.co/docs/transformers)

---

## License

This implementation is provided as-is. BGE-reranker-large model license: MIT