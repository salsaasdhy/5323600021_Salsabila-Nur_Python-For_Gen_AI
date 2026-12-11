# ============================================================
# Module 20 - Evaluation & Observability
# 20.5 Automated Regression Testing
# ------------------------------------------------------------
# Jalankan 2x: run pertama menyimpan baseline, run kedua membandingkan dengan baseline.
# ============================================================

# ── Dari 20.4 (diperlukan: RAGEvalCase, run_eval_suite) ──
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

# ── Akhir kode dari 20.4 ──


import json, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Callable


@dataclass
class RegressionTestCase:
    id:       str
    input:    dict      # request payload
    expected: dict      # expected keys/values in response
    eval_fns: list[str] # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str = "baselines/eval_baseline.json"):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text())
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2))
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric":   metric,
                    "baseline": baseline_score,
                    "current":  current_score,
                    "drop":     round(drop, 4),
                })
        return regressions


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(RAGEvalCase(
            question=tc["question"],
            context=context or tc.get("context", ""),
            answer=result.get("answer", ""),
            ground_truth=tc["ground_truth"],
        ))

    current_results = run_eval_suite(eval_cases)
    regressions = suite.compare_to_baseline(current_results)

    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} → {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
KNOWLEDGE = [
    "RAG stands for Retrieval-Augmented Generation.",
    "A chunk overlap of 10 to 15 percent preserves context at chunk boundaries.",
    "ChromaDB is popular for local development; Pinecone is common in production.",
]


def pipeline_fn(question: str) -> dict:
    """Pipeline RAG sederhana: ambil dokumen dengan kata yang paling banyak sama, lalu generate."""
    q = set(question.lower().split())
    best = sorted(KNOWLEDGE, key=lambda d: len(q & set(d.lower().split())), reverse=True)[:2]
    context = "\n".join(best)
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=512,
        messages=[
            {"role": "system", "content": f"Answer using ONLY this context:\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    return {"answer": response.choices[0].message.content, "sources": [{"text": t} for t in best]}


test_cases = [
    {"question": "What does RAG stand for?", "context": KNOWLEDGE[0], "ground_truth": "Retrieval-Augmented Generation"},
    {"question": "What chunk overlap is recommended?", "context": KNOWLEDGE[1], "ground_truth": "10 to 15 percent"},
    {"question": "Which vector database is popular for local development?", "context": KNOWLEDGE[2], "ground_truth": "ChromaDB"},
]

suite = RegressionSuite(baseline_path="baselines/eval_baseline.json")
if not suite.baseline_path.exists():
    print("Baseline belum ada → menjalankan eval dan menyimpan baseline...")
    cases = []
    for tc in test_cases:
        out = pipeline_fn(tc["question"])
        cases.append(RAGEvalCase(tc["question"], "\n\n".join(s["text"] for s in out["sources"]),
                                 out["answer"], tc["ground_truth"]))
    baseline = run_eval_suite(cases)
    suite.save_baseline(baseline)
    print("Baseline:", baseline["summary"])
    print("Jalankan file ini sekali lagi untuk cek regresi.")
else:
    ok = run_regression_check(pipeline_fn, test_cases, suite)
    print("PASS" if ok else "FAIL")
