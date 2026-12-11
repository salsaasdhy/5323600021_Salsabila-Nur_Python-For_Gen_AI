# 15.2 Chunking Strategies - Strategy 2: Recursive character splitting
# (tanpa API key)
from dataclasses import dataclass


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

    # Cari posisi tiap raw chunk di teks asli (berurutan)
    positions: list[int] = []
    search_from = 0
    for raw in raw_chunks:
        pos = text.find(raw, search_from)
        if pos == -1:
            pos = search_from
        positions.append(pos)
        search_from = pos + len(raw)

    # Add overlap from previous chunk
    chunks: list[Chunk] = []
    for i, raw in enumerate(raw_chunks):
        start = positions[i]
        chunk_text = raw
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk_text = suffix + raw
            start = max(0, start - len(suffix))
        chunks.append(Chunk(
            text=chunk_text,
            doc_id=doc_id,
            chunk_index=i,
            char_start=start,
            char_end=positions[i] + len(raw),
        ))
    return chunks


text = """
RAG stands for Retrieval-Augmented Generation.
It combines a retriever and a generator. The retriever finds relevant
documents from a knowledge base. The generator uses those documents
to produce a grounded answer.

There are three main variants of RAG: naive RAG, advanced RAG, and
modular RAG. Each offers different trade-offs in complexity and quality.
"""

chunks = recursive_split(text.strip(), "rag_doc", chunk_size=150, overlap=20)
for c in chunks:
    print(f"  Chunk {c.chunk_index} ({len(c.text)} chars, "
          f"char {c.char_start}-{c.char_end}): {c.text[:60]!r}...")
