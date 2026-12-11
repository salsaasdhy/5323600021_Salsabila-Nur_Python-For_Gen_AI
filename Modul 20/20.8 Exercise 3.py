# ============================================================
# Module 20 - Evaluation & Observability
# 20.8 Exercise 3
# ------------------------------------------------------------
# Implement a HallucinationMonitor that: (a) samples 10% of all
# production responses randomly, (b) runs eval_hallucination on each
# sample, (c) stores results in SQLite, and (d) exposes a GET
# /monitoring/hallucination-rate endpoint returning the 7-day rolling
# rate.
# ------------------------------------------------------------
# Jalankan: python "20.8 Exercise 3.py", lalu di /docs panggil POST /v1/ask beberapa kali
# dan cek GET /monitoring/hallucination-rate.
# Tip demo: set HALLUCINATION_SAMPLE_RATE=1.0 di .env supaya semua respons dievaluasi.
# ============================================================

import random, sqlite3, time, asyncio
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel, Field

# ═══════════ Dari 20.4: LLM-as-judge ═══════════
import os, json
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)
JUDGE_MODEL = "openai/gpt-4o-mini"


@dataclass
class EvalScore:
    score:     float   # 0.0 – 1.0
    reasoning: str
    passed:    bool


def judge(system: str, user: str) -> EvalScore:
    """Call the judge LLM and parse a structured score."""
    resp = openai_client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    score = float(data.get("score", 0.0))
    return EvalScore(
        score=score,
        reasoning=data.get("reasoning", ""),
        passed=score >= 0.7,
    )


def eval_faithfulness(answer: str, context: str) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system="""Score whether the answer is fully grounded in the context.
1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system="""Score how well the answer addresses the question.
1.0 = completely and directly answers. 0.0 = irrelevant or evasive.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system="""Check whether the answer introduces facts NOT present in the context.
1.0 = no hallucination detected. 0.0 = clear hallucination found.
Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_conciseness(question: str, answer: str, ideal_words: int = 100) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    # Blend length ratio with LLM score
    llm_score = judge(
        system=f"""Score the answer's conciseness for the question.
Ideal length is around {ideal_words} words.
1.0 = perfectly concise. 0.0 = extremely verbose or padded.
Return JSON: {{"score": float, "reasoning": "one sentence"}}""",
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(score=round(combined, 3), reasoning=llm_score.reasoning, passed=combined >= 0.7)


# ── Run a full eval suite ─────────────────────────────────────────────────────
@dataclass
class RAGEvalCase:
    question:     str
    context:      str
    answer:       str
    ground_truth: str


def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        result = {
            "question":         case.question,
            "faithfulness":     eval_faithfulness(case.answer, case.context).score,
            "answer_relevance": eval_answer_relevance(case.question, case.answer).score,
            "hallucination":    eval_hallucination(case.answer, case.context).score,
        }
        results.append(result)

    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {
        m: round(sum(r[m] for r in results) / len(results), 4)
        for m in metrics
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


# ═══════════ Latihan: HallucinationMonitor ═══════════
class HallucinationMonitor:
    """
    (a) sample X% respons produksi secara acak, (b) jalankan eval_hallucination,
    (c) simpan ke SQLite, (d) hitung hallucination rate 7 hari terakhir.
    """

    def __init__(self, db_path: str = "hallucination_monitor.db", sample_rate: float = 0.10,
                 threshold: float = 0.7):
        self.db_path = db_path
        self.sample_rate = sample_rate
        self.threshold = threshold   # skor < threshold dianggap halusinasi
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL, question TEXT, answer TEXT, context TEXT,
                score REAL NOT NULL, hallucinated INTEGER NOT NULL, reasoning TEXT)""")

    def should_sample(self) -> bool:
        return random.random() < self.sample_rate

    def evaluate_and_store(self, question: str, answer: str, context: str) -> None:
        result = eval_hallucination(answer, context)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO samples (ts, question, answer, context, score, hallucinated, reasoning) VALUES (?,?,?,?,?,?,?)",
                (time.time(), question, answer, context, result.score,
                 int(result.score < self.threshold), result.reasoning),
            )

    def rolling_rate(self, days: int = 7) -> dict:
        since = time.time() - days * 86400
        with sqlite3.connect(self.db_path) as conn:
            n, flagged, avg = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hallucinated), 0), AVG(score) FROM samples WHERE ts >= ?",
                (since,)).fetchone()
        return {
            "window_days": days,
            "samples": n,
            "hallucinated": flagged,
            "hallucination_rate": round(flagged / n, 4) if n else 0.0,
            "avg_score": round(avg, 4) if avg is not None else None,
        }


# Basis pengetahuan kecil untuk endpoint contoh
KNOWLEDGE = {
    "rag": "RAG stands for Retrieval-Augmented Generation. It retrieves documents at query time.",
    "chroma": "ChromaDB is an open-source vector database that can run locally.",
    "sse": "Server-Sent Events stream data from server to client over HTTP.",
}

monitor = HallucinationMonitor(sample_rate=float(os.environ.get("HALLUCINATION_SAMPLE_RATE", "0.10")))
app = FastAPI(title="Chat API with Hallucination Monitoring")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.post("/v1/ask")
async def ask(request: AskRequest, background_tasks: BackgroundTasks) -> dict:
    q_words = set(request.question.lower().split())
    context = "\n".join(v for k, v in KNOWLEDGE.items() if k in q_words) or "\n".join(KNOWLEDGE.values())
    response = await asyncio.to_thread(
        openai_client.chat.completions.create,
        model="openai/gpt-4o-mini",
        max_tokens=512,
        messages=[
            {"role": "system", "content": f"Answer using ONLY this context:\n{context}"},
            {"role": "user", "content": request.question},
        ],
    )
    answer = response.choices[0].message.content
    sampled = monitor.should_sample()
    if sampled:
        # evaluasi di background → respons ke user tidak tertunda
        background_tasks.add_task(monitor.evaluate_and_store, request.question, answer, context)
    return {"answer": answer, "sampled_for_monitoring": sampled}


@app.get("/monitoring/hallucination-rate")
async def hallucination_rate() -> dict:
    return monitor.rolling_rate(days=7)


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
