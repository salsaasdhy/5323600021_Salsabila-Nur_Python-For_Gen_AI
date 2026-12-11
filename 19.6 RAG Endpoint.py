# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.6 RAG Endpoint
# ------------------------------------------------------------
# Jalankan: python "19.6 RAG Endpoint.py", lalu buka /docs:
# 1) POST /v1/rag/index  {"collection_name": "default", "documents": [{"text": "RAG stands for Retrieval-Augmented Generation.", "metadata": {"source": "guide"}}]}
# 2) POST /v1/rag/query  {"query": "What does RAG stand for?", "k": 1}
# ============================================================

# src/routers/rag.py
from fastapi import APIRouter, Request, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional
import time

router = APIRouter()


class RAGRequest(BaseModel):
    query:           str            = Field(..., min_length=1)
    collection_name: str            = Field(default="default")
    k:               int            = Field(default=5, ge=1, le=20)
    model:           str            = Field(default="openai/gpt-4o-mini")
    metadata_filter: Optional[dict] = None


class RAGResponse(BaseModel):
    answer:      str
    sources:     list[dict]
    chunks_used: int
    latency_ms:  float


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    oai = req.app.state.openai

    # 1. Embed query
    emb_resp = await oai.embeddings.create(
        model="openai/text-embedding-3-small",
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    # 2. Retrieve from ChromaDB (stored in app state)
    collection = getattr(req.app.state, "chroma_collections", {}).get(
        request.collection_name
    )
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results":        min(request.k, collection.count()),
        "include":          ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas  = results["metadatas"][0]
    dists  = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[], chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}"
        for chunk, m in zip(chunks, metas)
    )

    # 4. Generate
    response = await oai.chat.completions.create(
        model=request.model,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": """Answer the question using ONLY the provided context.
If the context is insufficient, say so clearly. Do not hallucinate."""},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"},
        ],
    )
    answer = response.choices[0].message.content

    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer      = answer,
        sources     = sources,
        chunks_used = len(chunks),
        latency_ms  = round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    # Lazy-init ChromaDB collections in app state
    if not hasattr(req.app.state, "chroma_collections"):
        import chromadb
        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    oai = req.app.state.openai

    texts = [d["text"] for d in documents]
    metas = [d.get("metadata", {}) for d in documents]

    # Embed in batch
    emb_resp = await oai.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]

    col.add(
        ids        = [f"{collection_name}_{i}_{hash(t) % 10**8}" for i, t in enumerate(texts)],
        documents  = texts,
        embeddings = embeddings,
        metadatas  = metas,
    )
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
import os, time, uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Inisialisasi OpenAI client menggunakan OpenRouter (chat + embedding)
    app.state.openai = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
    app.state.start_time = time.time()
    yield
    await app.state.openai.close()


app = FastAPI(title="Demo 19.6 RAG", lifespan=lifespan)
app.include_router(router, prefix="/v1")

if __name__ == "__main__":
    print("Server jalan → buka http://127.0.0.1:8000/docs untuk mencoba endpoint")
    uvicorn.run(app, host="127.0.0.1", port=8000)
