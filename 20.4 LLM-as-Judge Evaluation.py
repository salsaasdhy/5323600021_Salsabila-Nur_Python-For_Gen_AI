# ============================================================
# Module 20 - Evaluation & Observability
# 20.4 LLM-as-Judge Evaluation
# ------------------------------------------------------------
# Jalankan: python "20.4 LLM-as-Judge Evaluation.py"
# ============================================================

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


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
context = "The Eiffel Tower is in Paris. It was completed in 1889 and is about 330 metres tall."
cases = [
    RAGEvalCase(
        question="When was the Eiffel Tower completed?",
        context=context,
        answer="The Eiffel Tower was completed in 1889.",
        ground_truth="1889",
    ),
    RAGEvalCase(
        question="When was the Eiffel Tower completed?",
        context=context,
        answer="It was completed in 1925 by Napoleon and is painted gold every year.",
        ground_truth="1889",
    ),
]

report = run_eval_suite(cases)
print("========== PER CASE ==========")
for r in report["results"]:
    print(r)
print("\n========== SUMMARY ==========")
print(report["summary"])

c = eval_conciseness(cases[0].question, "Well, " * 60 + "it was 1889.", ideal_words=20)
print(f"\nConciseness (jawaban bertele-tele): {c.score} passed={c.passed} - {c.reasoning}")
