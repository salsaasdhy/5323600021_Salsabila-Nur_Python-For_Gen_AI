# 15.4 The Retrieval Pipeline (butuh OPENROUTER_API_KEY)
import os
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


def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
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
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        total = self._collection.count()
        if total == 0:
            return []

        q_embedding = embed_texts([query])[0]

        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── Siapkan koleksi demo (supaya file ini bisa jalan sendiri) ─────────────────
chroma = chromadb.PersistentClient(path="/tmp/rag_index")
collection = chroma.get_or_create_collection(
    name="modul15_retrieval", metadata={"hnsw:space": "cosine"}
)

demo_docs = [
    ("rag_guide", 0, "RAG retrieves relevant documents at inference time and injects them into the prompt."),
    ("rag_guide", 1, "Chunking splits long documents into smaller pieces. Good chunks are self-contained."),
    ("vector_db", 0, "A vector database stores embeddings and supports similarity search."),
    ("vector_db", 1, "Cosine similarity measures the angle between two embedding vectors."),
]
if collection.count() == 0:
    texts = [t for _, _, t in demo_docs]
    collection.add(
        ids=[f"{d}_chunk_{i}" for d, i, _ in demo_docs],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[{"doc_id": d, "chunk_index": i} for d, i, _ in demo_docs],
    )

# ── Demo ──────────────────────────────────────────────────────────────────────
retriever = RAGRetriever(collection)

query = "How does a vector database measure similarity?"
print(f"Query: {query}\n")
for r in retriever.retrieve(query, k=3):
    print(f"  [{r.score:.4f}] {r.doc_id} chunk {r.chunk_index}: {r.text[:70]!r}")

# Dengan metadata filter: hanya cari di dokumen tertentu
print("\nFilter doc_id = rag_guide:")
for r in retriever.retrieve(query, k=3, metadata_filter={"doc_id": {"$eq": "rag_guide"}}):
    print(f"  [{r.score:.4f}] {r.doc_id} chunk {r.chunk_index}: {r.text[:70]!r}")
