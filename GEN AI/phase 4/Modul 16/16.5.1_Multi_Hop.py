# 16.5 Multi-Hop Reasoning (butuh OPENROUTER_API_KEY)
#
# Beberapa pertanyaan butuh lebih dari satu kali retrieval: jawaban dari
# langkah pertama menentukan apa yang harus dicari di langkah kedua.
import json
import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o"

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


# ── 16.5 Multi-hop ────────────────────────────────────────────────────────────
def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
) -> dict:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return {"needs_more": False, "follow_up_queries": []}


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.

    Hop 1:  Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        # Ambil follow-up query pertama yang belum pernah dipakai
        next_query = next(
            (q for q in check["follow_up_queries"] if q not in queries_used), None
        )
        if next_query is None:
            break
        queries_used.append(next_query)
        print(f"  Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chroma = chromadb.PersistentClient(path="/tmp/rag_index")
    collection = chroma.get_or_create_collection(
        name="modul16_multihop", metadata={"hnsw:space": "cosine"}
    )

    # Pertanyaan demo butuh 2 langkah: siapa pembuat ChromaDB-nya -> di mana
    # perusahaan itu berkantor pusat.
    demo_docs = [
        ("company", 0, "The vector database used by Project Atlas was built by a startup called Nimbus Labs."),
        ("company", 1, "Project Atlas is an internal RAG assistant for the support team."),
        ("nimbus", 0, "Nimbus Labs is headquartered in Bandung, Indonesia, and was founded in 2021."),
        ("nimbus", 1, "Nimbus Labs has 40 employees working on open-source retrieval tools."),
        ("misc", 0, "BM25 is a keyword-based ranking function used in search engines."),
    ]
    if collection.count() == 0:
        texts = [t for _, _, t in demo_docs]
        collection.add(
            ids=[f"{d}_chunk_{i}" for d, i, _ in demo_docs],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[{"doc_id": d, "chunk_index": i} for d, i, _ in demo_docs],
        )

    retriever = RAGRetriever(collection)
    question = "In which city is the company that built Project Atlas's vector database located?"

    print(f"Question: {question}")
    result = multi_hop_rag(question, retriever, max_hops=3, k_per_hop=2)

    print(f"\nTotal hops: {result['hops']}")
    print("Queries used:")
    for q in result["queries_used"]:
        print(f"  - {q}")
    print("\nChunks collected:")
    for c in result["chunks"]:
        print(f"  [{c.score:.4f}] {c.doc_id}: {c.text}")
