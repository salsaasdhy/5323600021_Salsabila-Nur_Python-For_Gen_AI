# ai_backend (Module 19.2 – 19.9)

Struktur proyek dari 19.2, berisi kode 19.3 (main), 19.4 (models), 19.5 (chat), 19.6 (rag), 19.8 (health) dan test 19.9.

```
ai_backend/
  src/
    main.py              ← FastAPI app, middleware, lifespan
    routers/chat.py      ← /v1/chat, /v1/chat/stream
    routers/rag.py       ← /v1/rag/index, /v1/rag/query
    routers/health.py    ← /health, /metrics
    models/requests.py   ← Pydantic request models
    models/responses.py  ← Pydantic response models
  tests/test_chat.py
```

Butuh `.env` berisi `OPENROUTER_KEY=...` (di folder ai_backend atau folder induknya).

```bash
cd ai_backend

# Development - hot reload
uvicorn src.main:app --reload --port 8000

# Production - multiple workers
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4

# With gunicorn (more robust process management)
pip install gunicorn
gunicorn src.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# Run tests
pytest tests/ -v

# Test streaming with curl
curl -X POST http://localhost:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"messages": [{"role": "user", "content": "Count to 5 slowly."}], "stream": true}' \
  --no-buffer

# Index & query RAG
curl -X POST http://localhost:8000/v1/rag/index -H "Content-Type: application/json" \
  -d '{"collection_name": "default", "documents": [{"text": "RAG stands for Retrieval-Augmented Generation.", "metadata": {"source": "guide"}}]}'
curl -X POST http://localhost:8000/v1/rag/query -H "Content-Type: application/json" \
  -d '{"query": "What does RAG stand for?", "k": 1}'
```

Swagger UI: http://localhost:8000/docs
