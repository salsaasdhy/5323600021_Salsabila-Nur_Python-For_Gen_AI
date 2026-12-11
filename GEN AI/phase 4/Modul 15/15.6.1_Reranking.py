# 15.6 Reranking (butuh OPENROUTER_API_KEY)
import json
import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ── Embedding + Retriever (dari 15.3 & 15.4) ──────────────────────────────────
def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
    return all_embeddings


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection

    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []
        query_kwargs: dict = {
            "query_embeddings": [embed_texts([query])[0]],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        results = self._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0], results["distances"][0], results["metadatas"][0]
        ):
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── 15.6 Reranking ────────────────────────────────────────────────────────────
def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 → rerank → return top-3.
    """
    if not chunks:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i + 1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" key holding a list of integers,
one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""

    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",  # cheap model fine for scoring
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    try:
        raw = json.loads(response.choices[0].message.content)
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
        if len(scores) != len(chunks):
            raise ValueError("jumlah skor tidak sama dengan jumlah kandidat")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = list(zip(chunks, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)
    return reranked


# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


# ── Siapkan koleksi demo (supaya file ini bisa jalan sendiri) ─────────────────
chroma = chromadb.PersistentClient(path="/tmp/rag_index")
collection = chroma.get_or_create_collection(
    name="modul15_rerank", metadata={"hnsw:space": "cosine"}
)
demo_texts = [
    "Chunks should be semantically self-contained so they make sense on their own.",
    "Chunk overlap of 10-20% keeps context that spans chunk boundaries.",
    "A vector database stores embeddings and supports similarity search.",
    "Cosine similarity measures the angle between two embedding vectors.",
    "RAG retrieves documents at inference time and injects them into the prompt.",
]
if collection.count() == 0:
    collection.add(
        ids=[f"demo_chunk_{i}" for i in range(len(demo_texts))],
        documents=demo_texts,
        embeddings=embed_texts(demo_texts),
        metadatas=[{"doc_id": "demo", "chunk_index": i} for i in range(len(demo_texts))],
    )

# ── Demo ──────────────────────────────────────────────────────────────────────
retriever = RAGRetriever(collection)
query = "What makes a good chunk?"

print("Tanpa rerank (embedding similarity):")
for r in retriever.retrieve(query, k=4):
    print(f"  [{r.score:.4f}] {r.text[:70]!r}")

print("\nDengan rerank (LLM-as-judge, 4 kandidat -> top 2):")
for r in retrieve_and_rerank(query, retriever, first_pass_k=4, final_k=2):
    print(f"  [{r.score:.2f}] {r.text[:70]!r}")
