# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.10 Exercise 4
# ------------------------------------------------------------
# Write integration tests for the streaming endpoint using
# httpx.AsyncClient and verify that: (a) each chunk is valid SSE format,
# (b) a done event arrives at the end, and (c) the total token count in
# the done event is positive.
# ------------------------------------------------------------
# Jalankan: python "19.10 Exercise 4.py"   (atau: pytest "19.10 Exercise 4.py" -v)
# Catatan: test memanggil OpenRouter sungguhan (butuh OPENROUTER_KEY).
# ============================================================

import os, time, json, asyncio
from contextlib import asynccontextmanager
from typing import Optional, AsyncGenerator, Literal
import httpx
import pytest
from fastapi import FastAPI, Request, HTTPException, Depends, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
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



# ── App yang diuji (endpoint streaming 19.5) ──────────────────────────────────
app = FastAPI(title="Streaming chat under test", lifespan=lifespan)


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


# ── Streaming endpoint (Server-Sent Events) (dari 19.5) ───────────────────────────────────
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


@app.post("/v1/chat/stream")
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



# ══════════════════════════ Integration tests ══════════════════════════
@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    # ASGITransport tidak menjalankan lifespan → jalankan manual
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=60) as c:
            yield c


async def collect_sse(client: httpx.AsyncClient) -> tuple[list[str], list[dict]]:
    raw_chunks: list[str] = []
    async with client.stream(
        "POST", "/v1/chat/stream",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "Count to 5."}], "stream": True},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        buffer = ""
        async for text in resp.aiter_text():
            buffer += text
            while "\n\n" in buffer:
                event, buffer = buffer.split("\n\n", 1)
                raw_chunks.append(event + "\n\n")
        assert buffer == "", f"sisa data tanpa pemisah \\n\\n: {buffer!r}"
    events = [json.loads(c[len("data: "):].strip()) for c in raw_chunks]
    return raw_chunks, events


@pytest.mark.anyio
async def test_each_chunk_is_valid_sse(client):
    raw_chunks, _ = await collect_sse(client)
    assert raw_chunks, "tidak ada event yang diterima"
    for chunk in raw_chunks:
        assert chunk.startswith("data: ")
        assert chunk.endswith("\n\n")
        json.loads(chunk[len("data: "):].strip())  # harus JSON valid


@pytest.mark.anyio
async def test_done_event_arrives_last(client):
    _, events = await collect_sse(client)
    assert all(e["type"] != "error" for e in events), events
    assert events[-1]["type"] == "done"
    assert sum(1 for e in events if e["type"] == "done") == 1


@pytest.mark.anyio
async def test_done_event_token_count_positive(client):
    _, events = await collect_sse(client)
    done = events[-1]
    assert done["input_tokens"] + done["output_tokens"] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
