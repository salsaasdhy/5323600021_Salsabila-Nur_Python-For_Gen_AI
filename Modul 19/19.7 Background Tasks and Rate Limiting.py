# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.7 Background Tasks and Rate Limiting
# ============================================================

# Logging interactions in the background (non-blocking)
from fastapi import BackgroundTasks
import sqlite3, time, json


def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float):
    """Write interaction log to SQLite. Runs in a thread pool, non-blocking."""
    conn = sqlite3.connect("/tmp/interactions.db")
    conn.execute("CREATE TABLE IF NOT EXISTS logs (session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)")
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id, query, response[:500], tokens, latency_ms, time.time())
    )
    conn.commit()
    conn.close()

# Usage in any endpoint:
# background_tasks.add_task(log_to_db, session_id, query, answer, tokens, latency)


# ── Dari 19.5 (diperlukan oleh rate_limit_dep) ──
from fastapi import Depends
from fastapi.security import APIKeyHeader
from fastapi import Security

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    import os
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


# ── Simple token-bucket rate limiter ──────────────────────────────────────────
from collections import defaultdict
from fastapi import HTTPException, Request
import asyncio, time


class RateLimiter:
    """
    Token-bucket rate limiter keyed by API key or IP.
    Thread-safe with asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]

            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )

            self._buckets[key].append(now)


# Attach to app and use as dependency
rate_limiter = RateLimiter(requests_per_minute=60)


async def rate_limit_dep(req: Request, api_key: str = Depends(verify_api_key)):
    await rate_limiter.check(api_key)
    return api_key


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
import os
os.makedirs("/tmp", exist_ok=True)  # pastikan folder ada (Windows)


async def demo_rate_limiter():
    limiter = RateLimiter(requests_per_minute=3)
    for i in range(1, 6):
        try:
            await limiter.check("dev-key-123")
            print(f"Request {i}: diizinkan")
        except HTTPException as e:
            print(f"Request {i}: DITOLAK {e.status_code} - {e.detail}")


print("========== RATE LIMITER (3 request/menit) ==========")
asyncio.run(demo_rate_limiter())

print("\n========== BACKGROUND LOG KE SQLITE ==========")
log_to_db("session_demo", "What is RAG?", "RAG is Retrieval-Augmented Generation.", 42, 350.5)
conn = sqlite3.connect("/tmp/interactions.db")
rows = conn.execute("SELECT session_id, query, tokens, latency_ms FROM logs ORDER BY ts DESC LIMIT 3").fetchall()
conn.close()
for r in rows:
    print(" ", r)
