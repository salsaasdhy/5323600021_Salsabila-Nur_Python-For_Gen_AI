# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.5 Chat Endpoint with Streaming
# ------------------------------------------------------------
# Jalankan: python "19.5 Chat Endpoint with Streaming.py"
# Lalu coba di /docs (Authorize → X-API-Key: dev-key-123) atau curl:
# curl -X POST http://127.0.0.1:8000/v1/chat/stream -H "Content-Type: application/json" \
#   -H "X-API-Key: dev-key-123" -d '{"messages": [{"role": "user", "content": "Count to 5"}]}' --no-buffer
# ============================================================

# src/routers/chat.py
from fastapi import APIRouter, Request, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, AsyncGenerator, Literal
import json, time, asyncio

router = APIRouter()

# ── Pydantic models (inline for clarity) ──────────────────────────────────────
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str = "openai/gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: Optional[str] = None
    stream: bool = False

class ChatResponse(BaseModel):
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


# ── Auth dependency ───────────────────────────────────────────────────────────
from fastapi.security import APIKeyHeader
from fastapi import Security

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    import os
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


# ── Non-streaming endpoint ────────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> ChatResponse:
    start = time.perf_counter()
    client = req.app.state.openai

    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if request.system_prompt:
        api_messages = [{"role": "system", "content": request.system_prompt}] + api_messages

    response = await client.chat.completions.create(
        model=request.model,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        messages=api_messages,
    )

    return ChatResponse(
        response      = response.choices[0].message.content,
        model         = request.model,
        input_tokens  = response.usage.prompt_tokens,
        output_tokens = response.usage.completion_tokens,
        latency_ms    = round((time.perf_counter() - start) * 1000, 2),
    )


# ── Streaming endpoint (Server-Sent Events) ───────────────────────────────────
async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\\n\\n"
    Client reads: EventSource or fetch with ReadableStream
    """
    try:
        api_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + messages

        stream = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=api_messages,
            stream=True,
            stream_options={"include_usage": True},   # chunk terakhir berisi usage
        )

        input_tokens = output_tokens = 0
        async for chunk in stream:
            if chunk.usage:
                input_tokens = chunk.usage.prompt_tokens
                output_tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                event = json.dumps({"type": "token", "content": chunk.choices[0].delta.content})
                yield f"data: {event}\n\n"

        # Send final usage stats
        done_event = json.dumps({
            "type": "done",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })
        yield f"data: {done_event}\n\n"

    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    client = req.app.state.openai
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]

    return StreamingResponse(
        stream_chat_response(
            client        = client,
            messages      = api_messages,
            model         = request.model,
            max_tokens    = request.max_tokens,
            system_prompt = request.system_prompt,
        ),
        media_type = "text/event-stream",
        headers    = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering
            "Transfer-Encoding": "chunked",
        },
    )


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


app = FastAPI(title="Demo 19.5 Chat", lifespan=lifespan)
app.include_router(router, prefix="/v1")

if __name__ == "__main__":
    print("Server jalan → buka http://127.0.0.1:8000/docs untuk mencoba endpoint")
    uvicorn.run(app, host="127.0.0.1", port=8000)
