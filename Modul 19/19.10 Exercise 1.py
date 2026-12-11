# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.10 Exercise 1
# ------------------------------------------------------------
# Add a /v1/embed endpoint that accepts a list of texts and returns
# their embeddings as a list of float arrays. Validate that the list has
# at most 100 items.
# ------------------------------------------------------------
# Jalankan: python "19.10 Exercise 1.py"
# Coba: POST /v1/embed {"texts": ["hello", "world"]} (kirim 101 teks → 422)
# ============================================================

import os, time, json, asyncio
from contextlib import asynccontextmanager
from typing import Optional, Literal
from fastapi import FastAPI, Request, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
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


# ── Auth (dari 19.5) ──────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key



app = FastAPI(title="Embedding API", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)   # maksimal 100 teks
    model: str       = Field(default="openai/text-embedding-3-small")


class EmbedResponse(BaseModel):
    model:      str
    count:      int
    dimensions: int
    embeddings: list[list[float]]
    latency_ms: float


@app.post("/v1/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest, req: Request, api_key: str = Depends(verify_api_key)) -> EmbedResponse:
    start = time.perf_counter()
    if any(not t.strip() for t in request.texts):
        raise HTTPException(status_code=422, detail="Texts must not be empty strings.")

    resp = await req.app.state.openai.embeddings.create(model=request.model, input=request.texts)
    vectors = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]

    return EmbedResponse(
        model=request.model,
        count=len(vectors),
        dimensions=len(vectors[0]) if vectors else 0,
        embeddings=vectors,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs (Authorize → X-API-Key: dev-key-123)")
    uvicorn.run(app, host="127.0.0.1", port=8000)
