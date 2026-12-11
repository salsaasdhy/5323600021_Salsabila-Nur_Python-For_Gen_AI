# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.3 Core Application
# ------------------------------------------------------------
# Jalankan: python "19.3 Core Application.py"
# ============================================================

# src/main.py
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time, logging, os
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("ai_backend")


# ── Lifespan: startup and shutdown ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialise shared resources
    from openai import AsyncOpenAI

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
    log.info("Application started")

    yield

    # Shutdown: close connections, flush buffers
    await app.state.openai.close()
    log.info("Application shut down cleanly")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GenAI Backend API",
    version="1.0.0",
    description="Production API for LLM-powered features",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Include routers ───────────────────────────────────────────────────────────
# from src.routers import chat, rag, health
# app.include_router(chat.router, prefix="/v1", tags=["chat"])
# app.include_router(rag.router, prefix="/v1", tags=["rag"])
# app.include_router(health.router, tags=["ops"])
# (versi lengkap dengan router aktif ada di folder ai_backend)


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
import asyncio, uvicorn


@app.get("/demo/ask")
async def demo_ask(q: str, request: Request) -> dict:
    response = await request.app.state.openai.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": q}],
    )
    return {"question": q, "answer": response.choices[0].message.content}


if __name__ == "__main__":
    print("Server jalan → coba http://127.0.0.1:8000/demo/ask?q=Halo atau /docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
