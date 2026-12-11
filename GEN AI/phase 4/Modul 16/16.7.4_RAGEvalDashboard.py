# 16.7 Exercise 4: RAGEvalDashboard (20 Test Cases -> Save CSV + Print Report Table)
# Butuh OPENROUTER_API_KEY
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "openai/gpt-4o-mini"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


@dataclass
class EvalRow:
    id: int
    question: str
    ground_truth: str
    answer: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


class RAGEvalDashboard:
    """
    Menjalankan evaluasi RAG pada kumpulan test cases, menyimpan hasilnya ke CSV,
    dan mencetak tabel laporan per-pertanyaan beserta statistik agregat.
    """

    SYSTEM_PROMPT = (
        "Answer the question using ONLY the provided context. "
        "If the context lacks the answer, say 'I do not have enough information.'"
    )

    def __init__(self, collection, k: int = 2):
        self.collection = collection
        self.k = k
        self.results: list[EvalRow] = []

    def _retrieve_and_answer(self, question: str) -> tuple[str, str]:
        q_emb = embed_texts([question])[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(self.k, self.collection.count()),
            include=["documents"],
        )
        contexts = res["documents"][0]
        joined_context = "\n\n".join(contexts)

        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=200,
            temperature=0,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{joined_context}\n\nQuestion: {question}"},
            ],
        )
        return resp.choices[0].message.content.strip(), joined_context

    def _judge(self, instruction: str, payload: str) -> float:
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=80,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f'{instruction} Return JSON: {{"score": <float 0.0-1.0>}}'},
                {"role": "user", "content": payload},
            ],
        )
        try:
            val = float(json.loads(resp.choices[0].message.content).get("score", 0.0))
            return round(max(0.0, min(1.0, val)), 3)
        except (json.JSONDecodeError, TypeError, ValueError):
            return 0.0

    def run(self, test_cases: list[dict]) -> list[EvalRow]:
        self.results = []
        for idx, tc in enumerate(test_cases, start=1):
            q = tc["question"]
            gt = tc["ground_truth"]
            answer, ctx = self._retrieve_and_answer(q)

            faith = self._judge("Score faithfulness of Answer to Context (0-1).", f"Context:\n{ctx}\n\nAnswer:\n{answer}")
            relev = self._judge("Score how well Answer addresses Question (0-1).", f"Question: {q}\n\nAnswer:\n{answer}")
            recall = self._judge("Score how much Ground Truth is covered in Context (0-1).", f"Ground Truth: {gt}\n\nContext:\n{ctx}")

            self.results.append(EvalRow(idx, q, gt, answer, faith, relev, recall))
        return self.results

    def save_csv(self, output_path: str) -> None:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "question", "ground_truth", "answer", "faithfulness", "answer_relevance", "context_recall"],
            )
            writer.writeheader()
            for row in self.results:
                writer.writerow(asdict(row))
        print(f"Hasil evaluasi disimpan ke: {output_path}")

    def print_report(self) -> None:
        print("\n" + "=" * 82)
        print(f"{'ID':<4}{'Faith':>8}{'Relev':>8}{'Recall':>9}  {'Question'}")
        print("-" * 82)
        for r in self.results:
            print(f"{r.id:<4}{r.faithfulness:>8.2f}{r.answer_relevance:>8.2f}{r.context_recall:>9.2f}  {r.question[:54]}")

        print("\n" + "-" * 54)
        print(f"{'Aggregate Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
        print("-" * 54)
        for metric in ["faithfulness", "answer_relevance", "context_recall"]:
            vals = [getattr(r, metric) for r in self.results]
            print(f"{metric:<22}{sum(vals)/len(vals):>8.3f}{min(vals):>8.3f}{max(vals):>8.3f}")
        print("=" * 82)


if __name__ == "__main__":
    chroma = chromadb.EphemeralClient()
    col = chroma.create_collection(name="rag_dashboard_20", metadata={"hnsw:space": "cosine"})

    kb_docs = [
        "RAG consists of three stages: offline indexing, online retrieval, and online generation.",
        "Recommended chunk overlap is between 10% and 20% of the chunk size to preserve boundary context.",
        "HyDE generates a hypothetical answer using an LLM and embeds that answer for retrieval.",
        "Self-query retrieval uses an LLM to extract semantic intent and structured metadata filters.",
        "Reciprocal Rank Fusion uses the formula 1 / (k + rank) with a default constant k = 60.",
        "Hybrid search blends sparse BM25 scores and dense cosine similarity using weight alpha.",
        "Multi-hop RAG executes iterative retrieval rounds when initial context is incomplete.",
        "Context precision measures the proportion of retrieved chunks that are genuinely relevant.",
        "Faithfulness measures whether every factual claim in the generated answer is backed by context.",
        "ChromaDB uses HNSW indexing and supports cosine, l2, and inner product distance metrics.",
    ]
    col.add(
        ids=[f"kb_{i}" for i in range(len(kb_docs))],
        documents=kb_docs,
        embeddings=embed_texts(kb_docs),
    )

    TEST_CASES_20 = [
        {"question": "What are the three stages of RAG?", "ground_truth": "Offline indexing, online retrieval, and online generation."},
        {"question": "What percentage of chunk overlap is recommended?", "ground_truth": "10% to 20% of the chunk size."},
        {"question": "How does HyDE improve retrieval?", "ground_truth": "It generates and embeds a hypothetical answer instead of the raw query."},
        {"question": "What does self-query retrieval extract from a user query?", "ground_truth": "Semantic intent and structured metadata filters."},
        {"question": "What is the default k value in Reciprocal Rank Fusion?", "ground_truth": "k = 60."},
        {"question": "Which two retrieval signals are combined in hybrid search?", "ground_truth": "Sparse BM25 scores and dense cosine similarity."},
        {"question": "When is multi-hop RAG useful?", "ground_truth": "When initial retrieved context is incomplete and requires follow-up queries."},
        {"question": "What does context precision measure?", "ground_truth": "The proportion of retrieved chunks that are relevant."},
        {"question": "How is faithfulness defined in RAG evaluation?", "ground_truth": "Whether every factual claim in the answer is supported by the context."},
        {"question": "What index structure does ChromaDB use?", "ground_truth": "HNSW indexing."},
        {"question": "Which stage of RAG happens offline?", "ground_truth": "Indexing happens offline."},
        {"question": "Why do we add overlap between chunks?", "ground_truth": "To preserve context across chunk boundaries."},
        {"question": "Does HyDE embed the user query directly?", "ground_truth": "No, it embeds an LLM-generated hypothetical answer."},
        {"question": "What parameter controls the blend in hybrid search?", "ground_truth": "Weight alpha."},
        {"question": "What distance metrics does ChromaDB support?", "ground_truth": "Cosine, l2, and inner product."},
        {"question": "What is the RRF scoring formula?", "ground_truth": "1 / (k + rank)."},
        {"question": "Which stages of RAG run online?", "ground_truth": "Retrieval and generation."},
        {"question": "How many rounds does multi-hop RAG run?", "ground_truth": "Iterative rounds until enough context is gathered."},
        {"question": "What is the capital city of France?", "ground_truth": "Paris (not in knowledge base)."},
        {"question": "Who won the 2022 FIFA World Cup?", "ground_truth": "Argentina (not in knowledge base)."},
    ]

    dashboard = RAGEvalDashboard(col, k=2)
    print("Menjalankan evaluasi pada 20 test cases...")
    dashboard.run(TEST_CASES_20)

    csv_file = str(Path(__file__).resolve().parent / "rag_eval_results.csv")
    dashboard.save_csv(csv_file)
    dashboard.print_report()
