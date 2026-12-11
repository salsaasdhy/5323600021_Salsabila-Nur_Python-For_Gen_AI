# ============================================================
# Module 20 - Evaluation & Observability
# 20.8 Exercise 2
# ------------------------------------------------------------
# Build an automated nightly evaluation job: a Python script that loads
# 50 stored conversation pairs from SQLite, runs the full eval suite
# (faithfulness, answer relevance, hallucination), saves results to a
# dated JSON file, and sends a Slack webhook notification if any score
# drops below 0.75.
# ------------------------------------------------------------
# Jalankan: python "20.8 Exercise 2.py"   (coba cepat: --limit 5)
# Slack: isi SLACK_WEBHOOK_URL di .env (tanpa itu pesan hanya dicetak).
# Jadwal malam: cron  →  0 2 * * * cd /path/ke/folder && python "20.8 Exercise 2.py"
# atau Task Scheduler di Windows.
# ============================================================

import sqlite3, time, argparse, requests
from pathlib import Path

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


# ═══════════ Latihan: nightly evaluation job ═══════════
DB_PATH = "conversations.db"
RESULTS_DIR = Path("eval_results")
ALERT_THRESHOLD = 0.75

# (context, question, jawaban benar, jawaban berhalusinasi) - untuk mengisi DB contoh
SEED_FACTS = [
    ("Borobudur was built in the 9th century during the Sailendra dynasty.", "When was Borobudur built?",
     "It was built in the 9th century during the Sailendra dynasty.", "It was built in 1600 by the Dutch."),
    ("Python was created by Guido van Rossum and first released in 1991.", "Who created Python?",
     "Guido van Rossum created Python.", "Python was created by Linus Torvalds in 2005."),
    ("ChromaDB runs in-process and can persist data to disk.", "Can ChromaDB persist data?",
     "Yes, ChromaDB can persist data to disk.", "No, ChromaDB only works in the cloud."),
    ("The Cirata floating solar plant in West Java has a capacity of 145 MWac.", "What is the capacity of Cirata floating solar?",
     "It has a capacity of 145 MWac.", "It produces 5 GW and powers all of Java."),
    ("Batik was inscribed by UNESCO on 2 October 2009.", "When did UNESCO inscribe batik?",
     "UNESCO inscribed batik on 2 October 2009.", "UNESCO inscribed batik in 1945."),
    ("A chunk overlap of 10 to 15 percent preserves context at boundaries.", "What chunk overlap is recommended?",
     "An overlap of 10 to 15 percent.", "An overlap of 90 percent is mandatory."),
    ("FastAPI uses Pydantic models to validate request bodies.", "How does FastAPI validate requests?",
     "It validates request bodies with Pydantic models.", "It validates requests using XML schemas only."),
    ("Streamlit reruns the whole script on every interaction.", "What happens in Streamlit on each interaction?",
     "The whole script reruns from top to bottom.", "Only the changed widget's function is recompiled in C++."),
    ("Server-Sent Events stream data as lines starting with 'data:'.", "How are SSE events formatted?",
     "Each event is a line starting with 'data:'.", "SSE events are sent as binary protobuf frames."),
    ("LLM-as-judge uses a capable LLM to score responses.", "What is LLM-as-judge?",
     "It uses a capable LLM to score responses.", "It is a court that judges AI companies."),
]


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS conversation_pairs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL, context TEXT NOT NULL,
        answer TEXT NOT NULL, ground_truth TEXT NOT NULL,
        created_at REAL NOT NULL)""")
    return conn


def seed_if_empty(n: int = 50) -> None:
    """Isi DB dengan contoh percakapan bila masih kosong (20% sengaja berhalusinasi)."""
    with get_conn() as conn:
        if conn.execute("SELECT COUNT(*) FROM conversation_pairs").fetchone()[0] > 0:
            return
        rows = []
        for i in range(n):
            ctx, q, good, bad = SEED_FACTS[i % len(SEED_FACTS)]
            rows.append((q, ctx, bad if i % 5 == 4 else good, good, time.time()))
        conn.executemany("INSERT INTO conversation_pairs (question, context, answer, ground_truth, created_at) "
                         "VALUES (?,?,?,?,?)", rows)
        print(f"[seed] {n} contoh percakapan ditambahkan ke {DB_PATH}")


def load_pairs(limit: int = 50) -> list[RAGEvalCase]:
    with get_conn() as conn:
        rows = conn.execute("SELECT question, context, answer, ground_truth FROM conversation_pairs "
                            "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [RAGEvalCase(question=r[0], context=r[1], answer=r[2], ground_truth=r[3]) for r in rows]


def send_slack_alert(summary: dict, low: dict, result_path: Path) -> None:
    url = os.environ.get("SLACK_WEBHOOK_URL")
    lines = [f"• *{m}*: {s:.3f} (< {ALERT_THRESHOLD})" for m, s in low.items()]
    text = (f":warning: *Nightly eval {time.strftime('%Y-%m-%d')}*: skor di bawah {ALERT_THRESHOLD}\n"
            + "\n".join(lines) + f"\nn = {summary['n']} | file: {result_path.name}")
    if not url:
        print("[slack] SLACK_WEBHOOK_URL belum di-set, pesan tidak dikirim:\n" + text)
        return
    resp = requests.post(url, json={"text": text}, timeout=10)
    print(f"[slack] notifikasi terkirim (HTTP {resp.status_code})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nightly RAG evaluation job")
    parser.add_argument("--limit", type=int, default=50, help="Jumlah pasangan percakapan yang dievaluasi")
    args = parser.parse_args()

    seed_if_empty()
    cases = load_pairs(args.limit)
    print(f"Mengevaluasi {len(cases)} pasangan percakapan...")

    start = time.perf_counter()
    report = run_eval_suite(cases)
    report["run_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["duration_s"] = round(time.perf_counter() - start, 1)

    RESULTS_DIR.mkdir(exist_ok=True)
    result_path = RESULTS_DIR / f"eval_{time.strftime('%Y-%m-%d')}.json"
    result_path.write_text(json.dumps(report, indent=2))

    summary = report["summary"]
    print("\n========== RINGKASAN ==========")
    for m, s in summary.items():
        print(f"  {m:<18} {s}")
    print(f"Hasil disimpan ke {result_path.resolve()}")

    low = {m: s for m, s in summary.items() if m != "n" and s < ALERT_THRESHOLD}
    if low:
        send_slack_alert(summary, low, result_path)
    else:
        print("Semua skor ≥ 0.75, tidak ada notifikasi.")


if __name__ == "__main__":
    main()
