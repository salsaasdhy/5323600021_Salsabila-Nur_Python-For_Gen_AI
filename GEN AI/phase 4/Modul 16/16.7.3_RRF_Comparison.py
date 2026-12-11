# 16.7 Exercise 3: RRF Merging (BM25 + Dense + HyDE) vs Individual Methods using Precision@3
# Butuh OPENROUTER_API_KEY dan rank-bm25 (pip install rank-bm25)
import os
import re
from collections import defaultdict

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"

openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> np.ndarray:
    response = openai_client.embeddings.create(model=model, input=texts)
    vecs = np.array([e.embedding for e in sorted(response.data, key=lambda x: x.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def generate_hypothesis(query: str) -> str:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=150,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Write a concise 3-sentence factual answer to the query."},
            {"role": "user", "content": query},
        ],
    )
    return resp.choices[0].message.content.strip()


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60, top_n: int = 3) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_n]


DOCS = [
    ("d1", "BM25 is a lexical sparse retrieval algorithm relying on exact keyword term frequency and inverse document frequency."),
    ("d2", "Dense vector embeddings capture semantic meaning and synonyms even when exact keywords do not overlap."),
    ("d3", "Hypothetical Document Embeddings (HyDE) generates a synthetic answer passage to align query and document distributions."),
    ("d4", "Reciprocal Rank Fusion (RRF) combines ranked document lists from heterogeneous retrievers using 1/(k + rank)."),
    ("d5", "HNSW graph indexing enables sub-linear approximate nearest neighbor search across millions of high-dimensional vectors."),
    ("d6", "Metadata pre-filtering restricts vector search to chunks matching structured fields like year or author."),
    ("d7", "Chunk overlap of 10-20 percent prevents important sentences from being severed at chunk boundaries."),
    ("d8", "LLM-as-judge evaluates faithfulness by checking whether every claim in the answer is supported by retrieved context."),
]

EVAL_SET = [
    {"query": "exact keyword matching frequency algorithm", "relevant": {"d1"}},
    {"query": "BM25 sparse retrieval", "relevant": {"d1"}},
    {"query": "finding similar meaning without shared words", "relevant": {"d2"}},
    {"query": "embedding a fake generated answer for search", "relevant": {"d3"}},
    {"query": "combining rankings without normalizing scores", "relevant": {"d4"}},
    {"query": "HNSW approximate nearest neighbor graph", "relevant": {"d5"}},
    {"query": "filter chunks by year before vector distance", "relevant": {"d6"}},
    {"query": "avoid cutting sentences across chunk borders", "relevant": {"d7"}},
    {"query": "detecting hallucinations against retrieved context", "relevant": {"d8"}},
]


if __name__ == "__main__":
    doc_ids = [d[0] for d in DOCS]
    doc_texts = [d[1] for d in DOCS]

    # Build BM25 & Dense index
    bm25 = BM25Okapi([tokenize(t) for t in doc_texts])
    doc_matrix = embed_texts(doc_texts)

    k = 3
    metrics = {"BM25": [], "Dense": [], "HyDE": [], "RRF (All 3)": []}

    for item in EVAL_SET:
        q = item["query"]
        rel = item["relevant"]

        # (a) BM25 retrieval
        bm25_scores = bm25.get_scores(tokenize(q))
        bm25_rank = [doc_ids[i] for i in np.argsort(bm25_scores)[::-1]]

        # (b) Dense retrieval
        q_vec = embed_texts([q])[0]
        dense_scores = doc_matrix @ q_vec
        dense_rank = [doc_ids[i] for i in np.argsort(dense_scores)[::-1]]

        # (c) HyDE retrieval
        hyp = generate_hypothesis(q)
        h_vec = embed_texts([hyp])[0]
        hyde_scores = doc_matrix @ h_vec
        hyde_rank = [doc_ids[i] for i in np.argsort(hyde_scores)[::-1]]

        # RRF Merge of (a), (b), (c)
        rrf_top = reciprocal_rank_fusion([bm25_rank[:5], dense_rank[:5], hyde_rank[:5]], k=60, top_n=k)

        metrics["BM25"].append(sum(1 for d in bm25_rank[:k] if d in rel) / k)
        metrics["Dense"].append(sum(1 for d in dense_rank[:k] if d in rel) / k)
        metrics["HyDE"].append(sum(1 for d in hyde_rank[:k] if d in rel) / k)
        metrics["RRF (All 3)"].append(sum(1 for d in rrf_top if d in rel) / k)

    print("=== Perbandingan Precision@3: Individual vs RRF ===")
    for method, scores in metrics.items():
        print(f"  {method:<14}: {sum(scores) / len(scores):.4f}")
