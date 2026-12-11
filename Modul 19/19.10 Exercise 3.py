# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.10 Exercise 3
# ------------------------------------------------------------
# Add Prometheus metrics using prometheus-fastapi-instrumentator: track
# http_requests_total, http_request_duration_seconds, and a custom
# llm_tokens_total counter. Expose at /metrics.
# ------------------------------------------------------------
# Install: pip install prometheus-fastapi-instrumentator
# Jalankan: python "19.10 Exercise 3.py", panggil POST /v1/chat beberapa kali,
# lalu buka http://127.0.0.1:8000/metrics dan cari llm_tokens_total
# ============================================================

import os, time, json, asyncio
from contextlib import asynccontextmanager
from typing import Optional, Literal
from fastapi import FastAPI, Request, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from dotenv import load_dotenv

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter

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



app = FastAPI(title="Chat API with Prometheus metrics", lifespan=lifespan)

# http_requests_total & http_request_duration_seconds otomatis dari instrumentator
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

# Custom counter untuk token LLM
LLM_TOKENS = Counter(
    "llm_tokens_total",
    "Total LLM tokens processed",
    ["model", "type"],   # type = input | output
)
MODEL_NAME = "openai/gpt-4o-mini"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)
    system_prompt: Optional[str] = None


@app.post("/v1/chat")
async def chat(request: ChatRequest, req: Request, api_key: str = Depends(verify_api_key)) -> dict:
    start = time.perf_counter()
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if request.system_prompt:
        api_messages = [{"role": "system", "content": request.system_prompt}] + api_messages

    response = await req.app.state.openai.chat.completions.create(
        model=MODEL_NAME, max_tokens=1024, messages=api_messages)
    answer = response.choices[0].message.content

    in_tok = response.usage.prompt_tokens
    out_tok = response.usage.completion_tokens
    LLM_TOKENS.labels(model=MODEL_NAME, type="input").inc(in_tok)
    LLM_TOKENS.labels(model=MODEL_NAME, type="output").inc(out_tok)

    return {"response": answer, "input_tokens": in_tok, "output_tokens": out_tok,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2)}


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs (Authorize → X-API-Key: dev-key-123); metrics di /metrics")
    uvicorn.run(app, host="127.0.0.1", port=8000)
