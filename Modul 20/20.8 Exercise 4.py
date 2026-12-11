# ============================================================
# Module 20 - Evaluation & Observability
# 20.8 Exercise 4
# ------------------------------------------------------------
# Build a complete cost attribution system: instrument every LLM call to
# record model, input tokens, output tokens, and session ID. Expose a
# GET /analytics/cost?session_id=X endpoint returning total cost for
# that session, and a GET /analytics/cost/daily returning per-day totals
# for the last 30 days.
# ------------------------------------------------------------
# Jalankan: python "20.8 Exercise 4.py", lalu di /docs:
# 1) POST /v1/chat {"message": "Hello", "session_id": "s1"} (beberapa kali)
# 2) GET  /analytics/cost?session_id=s1      3) GET /analytics/cost/daily
# Token diambil dari response.usage yang dikirim OpenRouter.
# ============================================================

import os, time, sqlite3, asyncio, uuid
from datetime import datetime, timedelta
from typing import Optional
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL = "openai/gpt-4o-mini"

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)

# Harga per 1 juta token (USD). Sesuaikan dengan harga terbaru di halaman model OpenRouter.
PRICING = {
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "openai/gpt-4o":      {"input": 2.50, "output": 10.00},
}



class CostTracker:
    def __init__(self, db_path: str = "llm_costs.db"):
        self.db_path = db_path
        with sqlite3.connect(db_path) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL, day TEXT NOT NULL, session_id TEXT NOT NULL,
                model TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_session ON llm_calls (session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_day ON llm_calls (day)")

    @staticmethod
    def cost(model: str, input_tokens: int, output_tokens: int) -> float:
        p = PRICING.get(model, {"input": 0.0, "output": 0.0})
        return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000

    def record(self, session_id: str, model: str, input_tokens: int, output_tokens: int) -> float:
        c = self.cost(model, input_tokens, output_tokens)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO llm_calls (ts, day, session_id, model, input_tokens, output_tokens, cost_usd) "
                "VALUES (?,?,?,?,?,?,?)",
                (time.time(), datetime.now().strftime("%Y-%m-%d"), session_id, model, input_tokens, output_tokens, c),
            )
        return c

    def session_cost(self, session_id: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            calls, inp, out, cost = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
                "COALESCE(SUM(cost_usd),0) FROM llm_calls WHERE session_id=?", (session_id,)).fetchone()
            by_model = conn.execute(
                "SELECT model, COUNT(*), SUM(cost_usd) FROM llm_calls WHERE session_id=? GROUP BY model",
                (session_id,)).fetchall()
        return {
            "session_id": session_id, "calls": calls,
            "input_tokens": inp, "output_tokens": out,
            "total_cost_usd": round(cost, 6),
            "by_model": [{"model": m, "calls": n, "cost_usd": round(c, 6)} for m, n, c in by_model],
        }

    def daily(self, days: int = 30) -> list[dict]:
        since = (datetime.now() - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT day, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
                "FROM llm_calls WHERE day >= ? GROUP BY day ORDER BY day", (since,)).fetchall()
        return [{"day": d, "calls": n, "input_tokens": i, "output_tokens": o, "cost_usd": round(c, 6)}
                for d, n, i, o, c in rows]


tracker = CostTracker()


def tracked_llm_call(session_id: str, messages: list[dict]) -> tuple[str, dict]:
    """Semua panggilan LLM lewat fungsi ini supaya selalu tercatat (model, token, session)."""
    response = openai_client.chat.completions.create(model=MODEL, max_tokens=1024, messages=messages)
    answer = response.choices[0].message.content
    in_tok = response.usage.prompt_tokens        # token sungguhan dari OpenRouter
    out_tok = response.usage.completion_tokens
    cost = tracker.record(session_id, MODEL, in_tok, out_tok)
    return answer, {"model": MODEL, "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": round(cost, 8)}


app = FastAPI(title="Chat API with Cost Attribution")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None


@app.post("/v1/chat")
async def chat(request: ChatRequest) -> dict:
    session_id = request.session_id or str(uuid.uuid4())[:8]
    answer, usage = await asyncio.to_thread(
        tracked_llm_call, session_id, [{"role": "user", "content": request.message}])
    return {"session_id": session_id, "response": answer, "usage": usage}


@app.get("/analytics/cost")
async def cost_by_session(session_id: str = Query(..., min_length=1)) -> dict:
    return tracker.session_cost(session_id)


@app.get("/analytics/cost/daily")
async def cost_daily() -> dict:
    days = tracker.daily(30)
    return {"days": days, "total_cost_usd": round(sum(d["cost_usd"] for d in days), 6)}


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
