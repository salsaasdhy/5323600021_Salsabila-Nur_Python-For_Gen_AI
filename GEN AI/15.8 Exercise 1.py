# ============================================================
# Module 15 - RAG Fundamentals
# 15.8 Exercise 1
# ------------------------------------------------------------
# Build a document ingestion CLI: python ingest.py --input-dir ./docs
# --chunk-strategy recursive --chunk-size 400 --overlap 50. It should
# scan all .txt and .md files, chunk them, and index them into a named
# ChromaDB collection.
# ============================================================


import os, json, argparse
import chromadb
from openai import OpenAI
from pathlib import Path
from dataclasses import dataclass, field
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


# ── Dari subbab sebelumnya (diperlukan agar file ini bisa jalan) ──

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split text into fixed-size character chunks with overlap.
    Fast and predictable, but may cut mid-sentence.
    """
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(
            text=text[start:end],
            doc_id=doc_id,
            chunk_index=idx,
            char_start=start,
            char_end=end,
        ))
        idx += 1
        start += chunk_size - overlap
    return chunks


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """
    Split on natural boundaries (paragraphs → sentences → words).
    Preserves semantic units better than fixed-size splitting.
    This is the same logic as LangChain's RecursiveCharacterTextSplitter.
    """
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

        # Recursively split any chunk still over the limit
        final: list[str] = []
        for chunk in result:
            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)
        return final

    raw_chunks = _split(text, separators)

    # Add overlap from previous chunk
    chunks_with_overlap: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk = suffix + chunk
        chunks_with_overlap.append(chunk)

    return [
        Chunk(text=c, doc_id=doc_id, chunk_index=i, char_start=0, char_end=len(c))
        for i, c in enumerate(chunks_with_overlap)
    ]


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


# ── Korpus demo ─────────────────────────────────────────────
DEMO_DOCS = {
    "rag_intro": (
        "RAG stands for Retrieval-Augmented Generation. It combines a retriever and a generator. "
        "The retriever finds relevant documents from a knowledge base at inference time. "
        "The generator, a large language model, uses those documents to produce a grounded answer. "
        "RAG lets a model answer questions about private data or recent events it was not trained on."
    ),
    "chunking": (
        "Chunking splits documents into pieces small enough to embed accurately. "
        "A chunk size of 256 to 512 tokens works well for dense technical text, and 128 to 256 for Q&A. "
        "An overlap of 10 to 15 percent of the chunk size preserves context at chunk boundaries. "
        "Recursive character splitting breaks text on paragraphs first, then sentences, then words."
    ),
    "embeddings": (
        "Embeddings are numerical vectors that capture the semantic meaning of text. "
        "OpenAI text-embedding-3-small produces 1536-dimensional vectors at low cost. "
        "Similar texts have embeddings with high cosine similarity."
    ),
    "vector_db": (
        "Vector databases store dense embeddings for semantic similarity search. "
        "ChromaDB is popular for local development because it runs in-process and persists to disk. "
        "Pinecone and Weaviate are common managed choices for production workloads."
    ),
    "bm25": (
        "BM25 is a sparse keyword retrieval algorithm based on term frequency and inverse document frequency. "
        "Hybrid search blends BM25 keyword matching with dense embedding retrieval to get the best of both."
    ),
    "evaluation": (
        "RAG evaluation measures context precision, context recall, faithfulness and answer relevance. "
        "Faithfulness checks that every claim in the answer is supported by the retrieved context. "
        "LLM-as-judge is a common way to score these metrics automatically."
    ),
}

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 1 - Document ingestion CLI
# Contoh pemakaian:
#   python "15.8 Exercise 1.py" --input-dir ./docs --chunk-strategy recursive --chunk-size 400 --overlap 50
# Jika folder input belum ada / kosong, script membuat beberapa file contoh dulu.

SUPPORTED_EXT = {".txt", ".md"}


def create_sample_docs(input_dir: Path) -> None:
    """Buat dokumen contoh supaya CLI bisa langsung dicoba."""
    input_dir.mkdir(parents=True, exist_ok=True)
    samples = {
        "rag_intro.md": "# RAG\n\n" + DEMO_DOCS["rag_intro"],
        "chunking.md": "# Chunking\n\n" + DEMO_DOCS["chunking"],
        "vector_db.txt": DEMO_DOCS["vector_db"],
        "evaluation.txt": DEMO_DOCS["evaluation"],
    }
    for name, text in samples.items():
        (input_dir / name).write_text(text, encoding="utf-8")
    print(f"[INFO] Folder '{input_dir}' kosong → {len(samples)} dokumen contoh dibuat.")


def scan_files(input_dir: Path) -> list[Path]:
    return sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)


def chunk_document(text: str, doc_id: str, strategy: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if strategy == "fixed":
        return fixed_char_chunk(text, doc_id, chunk_size=chunk_size, overlap=overlap)
    if strategy == "sentence":
        # chunk_size diartikan kira-kira: 1 kalimat ≈ 100 karakter
        sentences_per_chunk = max(2, chunk_size // 100)
        return sentence_chunk(text, doc_id, sentences_per_chunk=sentences_per_chunk, overlap_sentences=1)
    return recursive_split(text, doc_id, chunk_size=chunk_size, overlap=overlap)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest .txt/.md files ke ChromaDB")
    parser.add_argument("--input-dir", default="./docs", help="Folder berisi dokumen")
    parser.add_argument("--chunk-strategy", choices=["fixed", "recursive", "sentence"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--collection", default="ingested_docs", help="Nama koleksi ChromaDB")
    parser.add_argument("--persist-dir", default="./rag_index", help="Lokasi penyimpanan ChromaDB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)

    if not input_dir.exists() or not scan_files(input_dir):
        create_sample_docs(input_dir)

    files = scan_files(input_dir)
    print(f"\n========== INGEST ==========")
    print(f"Folder      : {input_dir.resolve()}")
    print(f"Strategi    : {args.chunk_strategy} (size={args.chunk_size}, overlap={args.overlap})")
    print(f"Koleksi     : {args.collection}")
    print(f"File ditemukan: {len(files)}")

    indexer = RAGIndexer(args.collection, persist_dir=args.persist_dir)
    total_chunks = 0
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            print(f"  - {path.name}: kosong, dilewati")
            continue
        doc_id = path.relative_to(input_dir).as_posix().replace("/", "__")
        chunks = chunk_document(text, doc_id, args.chunk_strategy, args.chunk_size, args.overlap)
        print(f"  - {path.name}: {len(chunks)} chunk")
        indexer.index_chunks(chunks, extra_metadata={
            "filename": path.name,
            "extension": path.suffix.lower(),
            "strategy": args.chunk_strategy,
        })
        total_chunks += len(chunks)

    print(f"\nSelesai. {total_chunks} chunk diproses, total di koleksi: {indexer.count}")


if __name__ == "__main__":
    main()
