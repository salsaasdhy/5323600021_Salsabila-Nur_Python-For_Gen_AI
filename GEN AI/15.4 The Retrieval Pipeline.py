# ============================================================
# Module 15 - RAG Fundamentals
# 15.4 The Retrieval Pipeline
# ============================================================


from dataclasses import dataclass


# ── Dari subbab sebelumnya (diperlukan agar file ini bisa jalan) ──

import os
import chromadb
from openai import OpenAI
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


from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


import re


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """
    Group a fixed number of sentences per chunk.
    Best for prose and narrative documents.
    """
    # Split on sentence endings - handles abbreviations imperfectly
    # but well enough for most technical text
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)

    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(Chunk(
            text=text_chunk,
            doc_id=doc_id,
            chunk_index=len(chunks),
            char_start=0,
            char_end=len(text_chunk),
        ))
    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100  # OpenAI accepts up to 2048 per call; use 100 for safety
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        batch_embeddings = [e.embedding for e in sorted(response.data, key=lambda x: x.index)]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# ── Indexing pipeline ─────────────────────────────────────────────────────────
class RAGIndexer:
    """
    Builds and manages a ChromaDB collection for RAG retrieval.
    Accepts pre-chunked Chunk objects, embeds them, and stores with metadata.
    """

    def __init__(self, collection_name: str, persist_dir: str = "/tmp/rag_index"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        """Embed and store chunks. Skips chunks already present by ID."""
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)

        ids = [cid for cid, _ in new_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                **(extra_metadata or {}),
            }
            for _, c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}")

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": {"$eq": doc_id}})
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks for doc '{doc_id}'")

    @property
    def count(self) -> int:
        return self._collection.count()

# ── Akhir kode dari subbab sebelumnya ──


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
        q_embedding = embed_texts([query])[0]

        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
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


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──

DOCS = {
    "rag_guide": (
        "Retrieval-Augmented Generation grounds LLM answers by retrieving relevant documents at query time. "
        "Hallucination is reduced because the model is instructed to answer only from the retrieved context. "
        "RAG also lets the model answer questions about private or recent data."
    ),
    "finetune": (
        "Fine-tuning updates model weights on a labelled dataset, which is costly and slow to refresh. "
        "It is best for teaching a model a new style or format, not new facts."
    ),
    "vector_db": (
        "Vector databases store dense embeddings for semantic similarity search. "
        "ChromaDB is popular for local development, while Pinecone and Weaviate are common in production."
    ),
    "chunking": (
        "Chunking splits documents into pieces small enough to embed accurately. "
        "An overlap of 10 to 15 percent of the chunk size preserves context at chunk boundaries."
    ),
}

indexer = RAGIndexer("demo_15_4")
for doc_id, text in DOCS.items():
    indexer.index_chunks(sentence_chunk(text, doc_id, sentences_per_chunk=1, overlap_sentences=0))
retriever = RAGRetriever(indexer._collection)

query = "Which vector database should I use locally?"
print(f"\nQuery: {query}")
print("\nHasil retrieval:")
for c in retriever.retrieve(query, k=3):
    print(f"  [{c.score:.4f}] {c.doc_id}: {c.text[:70]}...")

print("\nHasil retrieval dengan metadata filter (doc_id = chunking):")
for c in retriever.retrieve(query, k=3, metadata_filter={"doc_id": {"$eq": "chunking"}}):
    print(f"  [{c.score:.4f}] {c.doc_id}: {c.text[:70]}...")
