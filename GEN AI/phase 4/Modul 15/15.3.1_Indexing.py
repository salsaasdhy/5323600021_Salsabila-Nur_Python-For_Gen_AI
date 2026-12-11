# 15.3 Embedding and Indexing Pipeline (butuh OPENROUTER_API_KEY)
import os
from dataclasses import dataclass
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ── Chunking (dari 15.2) ──────────────────────────────────────────────────────
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """Split on natural boundaries (paragraphs → sentences → words)."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps or len(text) <= chunk_size:
            return [text]
        sep = seps[0]
        parts = text.split(sep) if sep else list(text)
        result: list[str] = []
        current = ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate
        if current:
            result.append(current)

        final: list[str] = []
        for chunk in result:
            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)
        return final

    raw_chunks = _split(text, separators)

    positions: list[int] = []
    search_from = 0
    for raw in raw_chunks:
        pos = text.find(raw, search_from)
        if pos == -1:
            pos = search_from
        positions.append(pos)
        search_from = pos + len(raw)

    chunks: list[Chunk] = []
    for i, raw in enumerate(raw_chunks):
        start = positions[i]
        chunk_text = raw
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk_text = suffix + raw
            start = max(0, start - len(suffix))
        chunks.append(Chunk(chunk_text, doc_id, i, start, positions[i] + len(raw)))
    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100  # OpenAI accepts up to 2048 per call; use 100 for safety
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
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


# ── Demo ──────────────────────────────────────────────────────────────────────
docs = {
    "rag_guide": """RAG stands for Retrieval-Augmented Generation. It retrieves
relevant documents at inference time and injects them into the prompt.

Chunking splits long documents into smaller pieces that can be embedded.
Good chunks are semantically self-contained.""",
    "vector_db": """A vector database stores embeddings and supports similarity search.
ChromaDB is an open-source vector database that runs locally.

Cosine similarity measures the angle between two embedding vectors.""",
}

indexer = RAGIndexer(collection_name="modul15_demo")

for doc_id, text in docs.items():
    chunks = recursive_split(text, doc_id, chunk_size=200, overlap=20)
    indexer.index_chunks(chunks, extra_metadata={"source": "modul15"})

print(f"Total chunks di koleksi: {indexer.count}")

# Jalankan dua kali: run kedua akan mencetak "All chunks already indexed."
# Contoh hapus dokumen:
# indexer.delete_document("vector_db")
