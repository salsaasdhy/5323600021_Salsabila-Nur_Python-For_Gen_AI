# 15.8 Exercise 4: Query Expansion (3 Paraphrases) + Reciprocal Rank Fusion (RRF)
# Butuh OPENROUTER_API_KEY
import json
import os
from collections import defaultdict
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    doc_id: str
    score: float


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    response = openai_client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


def generate_query_paraphrases(query: str, n: int = 3) -> list[str]:
    """Gunakan LLM untuk membuat 3 parafrase yang berbeda secara semantik."""
    prompt = f"""Generate {n} semantically diverse paraphrases of the search query below.
Each paraphrase should capture a different phrasing or angle to improve document retrieval.
Return ONLY a JSON object with a "paraphrases" key containing a list of {n} strings.

Original Query: {query}"""

    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        temperature=0.7,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        paraphrases = data.get("paraphrases", [])
        return [str(p).strip() for p in paraphrases[:n] if str(p).strip()]
    except (json.JSONDecodeError, AttributeError):
        return []


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Gabungkan hasil peringkat dari berbagai query menggunakan rumus RRF:
    RRF_score(d) = sum( 1 / (rrf_k + rank_i(d)) )
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, RetrievedChunk] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            rrf_scores[item.chunk_id] += 1.0 / (rrf_k + rank)
            if item.chunk_id not in chunk_map:
                chunk_map[item.chunk_id] = item

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_k]:
        chunk = chunk_map[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                doc_id=chunk.doc_id,
                score=round(rrf_scores[cid], 6),
            )
        )
    return fused


def retrieve_with_query_expansion(
    query: str,
    collection,
    per_query_k: int = 4,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    paraphrases = generate_query_paraphrases(query, n=3)
    all_queries = [query] + paraphrases

    print("4 Versi Query yang Di-embed:")
    for idx, q in enumerate(all_queries):
        label = "Original" if idx == 0 else f"Paraphrase {idx}"
        print(f"  [{label}] {q}")

    # Embed semua 4 versi query sekaligus dalam 1 batch API call
    query_embeddings = embed_texts(all_queries)

    ranked_lists: list[list[RetrievedChunk]] = []
    for q_emb in query_embeddings:
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=min(per_query_k, collection.count()),
            include=["documents", "distances", "metadatas"],
        )
        single_list: list[RetrievedChunk] = []
        for cid, text, dist, meta in zip(
            res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0]
        ):
            single_list.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    score=round(1 - dist / 2, 4),
                )
            )
        ranked_lists.append(single_list)

    return reciprocal_rank_fusion(ranked_lists, rrf_k=60, top_k=final_k)


if __name__ == "__main__":
    chroma = chromadb.EphemeralClient()
    collection = chroma.create_collection(name="modul15_rrf", metadata={"hnsw:space": "cosine"})

    docs = [
        ("chunk_0", "rag_intro", "RAG grounds LLM outputs by retrieving external documents before generation."),
        ("chunk_1", "rag_stale", "A stale vector index fails to reflect newly updated company policies."),
        ("chunk_2", "rag_hallucination", "LLMs may still hallucinate if they ignore retrieved context passages."),
        ("chunk_3", "chunking", "Semantic and recursive chunking keep related sentences together."),
        ("chunk_4", "rerank", "Two-stage retrieval fetches broad candidates and reranks them for precision."),
        ("chunk_5", "hybrid", "Combining keyword search with dense embeddings improves recall on rare terms."),
    ]
    collection.add(
        ids=[d[0] for d in docs],
        documents=[d[2] for d in docs],
        embeddings=embed_texts([d[2] for d in docs]),
        metadatas=[{"doc_id": d[1]} for d in docs],
    )

    user_query = "Why do RAG systems give outdated or wrong answers?"
    print(f"Query Utama: {user_query}\n")

    results = retrieve_with_query_expansion(user_query, collection, per_query_k=4, final_k=3)
    print("\n=== Hasil Akhir setelah Reciprocal Rank Fusion (Top 3) ===")
    for r in results:
        print(f"  [RRF: {r.score:.6f}] ({r.doc_id}) {r.text}")
