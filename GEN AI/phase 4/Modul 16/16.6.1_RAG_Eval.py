# 16.6 RAG Evaluation Framework (butuh OPENROUTER_API_KEY)
#
# Metrik utama:
#   - Context Precision : apakah semua chunk yang diambil memang relevan?
#   - Context Recall    : apakah konteks berisi semua info yang dibutuhkan?
#   - Faithfulness      : apakah jawaban hanya berdasarkan konteks (tanpa halusinasi)?
#   - Answer Relevance  : apakah jawaban benar-benar menjawab pertanyaan?
#
# File ini mengukur faithfulness, answer relevance, dan context recall
# dengan LLM-as-judge (gaya RAGAS).
import json
import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

JUDGE_MODEL = "openai/gpt-4o-mini"
GENERATE_MODEL = "openai/gpt-4o-mini"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline RAG sederhana (versi ringkas dari 15.7) supaya file ini berdiri sendiri
# ══════════════════════════════════════════════════════════════════════════════
def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
    return all_embeddings


class SimpleRAGPipeline:
    """Retrieve top-k chunk dari ChromaDB lalu generate jawaban."""

    SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""

    def __init__(self, collection, k: int = 3):
        self._collection = collection
        self.k = k

    def query(self, question: str) -> dict:
        results = self._collection.query(
            query_embeddings=[embed_texts([question])[0]],
            n_results=min(self.k, self._collection.count()),
            include=["documents", "distances", "metadatas"],
        )
        texts = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        context = "\n\n---\n\n".join(
            f"[Source {i + 1}: {m.get('doc_id', '')}]\n{t}" for i, (t, m) in enumerate(zip(texts, metas))
        )
        response = client.chat.completions.create(
            model=GENERATE_MODEL,
            max_tokens=512,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\n---\n\nQuestion: {question}"},
            ],
        )
        return {
            "question": question,
            "answer": response.choices[0].message.content,
            "sources": [
                {"doc_id": m.get("doc_id", ""), "score": round(1 - d / 2, 4)}
                for m, d in zip(metas, dists)
            ],
            "contexts": texts,  # teks chunk asli, dipakai untuk evaluasi
        }


# ══════════════════════════════════════════════════════════════════════════════
# 16.6 Evaluator
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def _judge(system_prompt: str, user_content: str) -> float:
    """Panggil LLM juri dan ambil field "score" (0-1) dari JSON-nya."""
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        score = float(data.get("score", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))  # jaga tetap di rentang 0-1


def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    return _judge(
        """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
        f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """Score how well the answer addresses the question."""
    return _judge(
        'Score how well the answer addresses the question. '
        'Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
        f"Question: {question}\n\nAnswer: {answer}",
    )


def evaluate_context_recall(context: str, ground_truth: str) -> float:
    """Score whether the context contains the key information from ground truth."""
    return _judge(
        'Score how much of the ground truth information is present in the context. '
        'Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
        f"Ground truth: {ground_truth}\n\nContext: {context}",
    )


def run_rag_eval(test_cases: list[dict], pipeline: SimpleRAGPipeline) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        # Di buku: context = gabungan doc_id saja ("simplified").
        # Di sini memakai teks chunk asli agar faithfulness & recall bermakna.
        context = "\n\n".join(output["contexts"])

        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    if not results:
        print("Tidak ada hasil evaluasi.")
        return

    print("\nPer-question scores:")
    print(f"{'#':<3}{'Faith':>7}{'Relev':>7}{'Recall':>8}  Question")
    for i, r in enumerate(results, start=1):
        print(f"{i:<3}{r.faithfulness:>7.2f}{r.answer_relevance:>7.2f}{r.context_recall:>8.2f}  {r.question[:50]}")

    print(f"\n{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores) / len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chroma = chromadb.PersistentClient(path="/tmp/rag_index")
    collection = chroma.get_or_create_collection(
        name="modul16_eval", metadata={"hnsw:space": "cosine"}
    )

    knowledge = [
        ("rag", 0, "RAG has three stages: indexing (offline), retrieval (online) and generation (online)."),
        ("rag", 1, "Common RAG failure modes are retrieval failure, context overflow, hallucination and a stale index."),
        ("chunking", 0, "Recommended chunk overlap is 10-20 percent of the chunk size."),
        ("hyde", 0, "HyDE embeds an LLM-generated hypothetical answer instead of the short query."),
        ("rrf", 0, "Reciprocal Rank Fusion scores each document as the sum of 1/(k + rank), with k=60 by default."),
    ]
    if collection.count() == 0:
        texts = [t for _, _, t in knowledge]
        collection.add(
            ids=[f"{d}_chunk_{i}" for d, i, _ in knowledge],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[{"doc_id": d, "chunk_index": i} for d, i, _ in knowledge],
        )

    test_cases = [
        {"question": "What are the three stages of RAG?",
         "ground_truth": "Indexing, retrieval and generation."},
        {"question": "How much chunk overlap is recommended?",
         "ground_truth": "10-20 percent of the chunk size."},
        {"question": "What is the default k constant in Reciprocal Rank Fusion?",
         "ground_truth": "k = 60."},
        {"question": "Who invented the transformer architecture?",  # tidak ada di knowledge base
         "ground_truth": "Vaswani et al. at Google in 2017."},
    ]

    pipeline = SimpleRAGPipeline(collection, k=2)
    results = run_rag_eval(test_cases, pipeline)
    print_eval_report(results)
