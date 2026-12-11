# src/indexer.py
import chromadb
import os
from openai import OpenAI
from pathlib import Path
from src.ingestion import DocumentChunk, ingest_file
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = "openai/text-embedding-3-small"
CHROMA_DIR = "data/chroma_db"


def get_embed_client() -> OpenAI:
    # Inisialisasi OpenAI client menggunakan OpenRouter
    return OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )


def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Embed in batches of 100."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
    return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_client = get_embed_client()

    def indexed_sources(self) -> list[str]:
        """Return list of unique source filenames in the index."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(self, path: str, chunk_size: int = 800, overlap: int = 100) -> int:
        """Ingest, embed, and index a file. Returns number of chunks added."""
        chunks = ingest_file(path, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0

        # Skip chunks already in the index
        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts, self._embed_client)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Remove all chunks for a given source file."""
        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def total_chunks(self) -> int:
        return self._collection.count()
