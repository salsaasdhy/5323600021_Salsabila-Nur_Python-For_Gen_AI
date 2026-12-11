# 15.8 Exercise 1: Document Ingestion CLI
# Contoh penggunaan:
# python 15.8.1_ingest.py --input-dir ./docs --chunk-strategy recursive --chunk-size 400 --overlap 50 --collection modul15_cli

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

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
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        if end == len(text):
            break
        idx += 1
        start += max(1, chunk_size - overlap)
    return chunks


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 400,
    overlap: int = 50,
    separators: list[str] | None = None,
) -> list[Chunk]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(txt: str, seps: list[str]) -> list[str]:
        if not seps or len(txt) <= chunk_size:
            return [txt]
        sep = seps[0]
        parts = txt.split(sep) if sep else list(txt)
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


def sentence_chunk(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[Chunk] = []
    current = ""
    idx = 0
    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) > chunk_size and current:
            chunks.append(Chunk(current, doc_id, idx, 0, len(current)))
            idx += 1
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail} {sent}".strip()
        else:
            current = candidate
    if current:
        chunks.append(Chunk(current, doc_id, idx, 0, len(current)))
    return chunks


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
    return all_embeddings


def ingest_directory(
    input_dir: str,
    collection_name: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
    persist_dir: str = "/tmp/rag_index",
) -> None:
    folder = Path(input_dir)
    if not folder.exists():
        # Buat folder sample otomatis jika belum ada agar langsung bisa dicoba
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "rag_overview.md").write_text(
            "# RAG Overview\n\nRetrieval-Augmented Generation combines information retrieval with LLM generation. "
            "It grounds responses in external knowledge bases and reduces hallucinations.\n\n"
            "Indexing happens offline while retrieval and generation happen online at query time.",
            encoding="utf-8",
        )
        (folder / "vector_search.txt").write_text(
            "Vector databases store dense numerical embeddings of text chunks. "
            "Cosine similarity and dot product are commonly used to find nearest neighbors in embedding space.",
            encoding="utf-8",
        )
        print(f"Folder '{input_dir}' tidak ditemukan, membuat folder & 2 file contoh otomatis...")

    files = sorted([p for p in folder.rglob("*") if p.suffix.lower() in {".txt", ".md"} and p.is_file()])
    if not files:
        print(f"Tidak ada file .txt atau .md di '{input_dir}'.")
        return

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    chunk_fn = {
        "fixed": fixed_char_chunk,
        "recursive": recursive_split,
        "sentence": sentence_chunk,
    }[strategy]

    all_chunks: list[tuple[Chunk, str]] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        doc_id = file_path.stem
        chunks = chunk_fn(content, doc_id, chunk_size=chunk_size, overlap=overlap)
        for c in chunks:
            all_chunks.append((c, str(file_path)))

    new_items = []
    for chunk, source_path in all_chunks:
        chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
        if not collection.get(ids=[chunk_id])["ids"]:
            new_items.append((chunk_id, chunk, source_path))

    if not new_items:
        print(f"Semua chunks dari {len(files)} file sudah terindeks di koleksi '{collection_name}'.")
        return

    texts = [c.text for _, c, _ in new_items]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[cid for cid, _, _ in new_items],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "source_file": src,
                "strategy": strategy,
            }
            for _, c, src in new_items
        ],
    )
    print(
        f"Berhasil mengindeks {len(new_items)} chunks dari {len(files)} file "
        f"ke koleksi '{collection_name}' (Total: {collection.count()})."
    )


def main():
    parser = argparse.ArgumentParser(description="Document Ingestion CLI for ChromaDB")
    parser.add_argument("--input-dir", type=str, default="./docs", help="Direktori input berisi file .txt dan .md")
    parser.add_argument(
        "--chunk-strategy",
        type=str,
        default="recursive",
        choices=["fixed", "recursive", "sentence"],
        help="Strategi chunking",
    )
    parser.add_argument("--chunk-size", type=int, default=400, help="Ukuran maksimal karakter per chunk")
    parser.add_argument("--overlap", type=int, default=50, help="Jumlah karakter overlap antar chunk")
    parser.add_argument("--collection", type=str, default="modul15_cli", help="Nama koleksi ChromaDB")
    parser.add_argument("--persist-dir", type=str, default="/tmp/rag_index", help="Direktori penyimpanan ChromaDB")
    args = parser.parse_args()

    ingest_directory(
        input_dir=args.input_dir,
        collection_name=args.collection,
        strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        persist_dir=args.persist_dir,
    )


if __name__ == "__main__":
    main()
