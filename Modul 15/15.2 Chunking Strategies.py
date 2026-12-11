# ============================================================
# Module 15 - RAG Fundamentals
# 15.2 Chunking Strategies
# ============================================================


# Strategy 1: Fixed-size character chunking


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


sample = "Large language models have changed AI. " * 20
chunks = fixed_char_chunk(sample, "doc_001", chunk_size=200, overlap=30)
print(f"Fixed chunks: {len(chunks)}")
print(f"  First: {chunks[0].text[:60]}...")
print(f"  Last:  {chunks[-1].text[:60]}...")


# Strategy 2: Recursive character splitting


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
    print(f"  Chunk {c.chunk_index} ({len(c.text)} chars): {c.text[:60]}...")


# Strategy 3: Sentence-aware chunking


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


doc = """RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time. Those documents are injected
into the context window. The model generates an answer from the context.
This avoids hallucination on factual questions. It also allows the model
to answer about recent events or private data it was not trained on."""

chunks = sentence_chunk(doc, "rag_intro", sentences_per_chunk=3, overlap_sentences=1)
for c in chunks:
    print(f"  Chunk {c.chunk_index}: {c.text[:80]}...")


# Choosing a strategy
# | Document type                         | Recommended strategy                 |
# |---------------------------------------|--------------------------------------|
# | Technical docs, code, structured text | Recursive split, chunk_size 400–600  |
# | Prose, articles, narratives           | Sentence-aware, 4–6 sentences        |
# | Short Q&A pairs                       | Fixed-size, chunk_size 128–256       |
# | PDFs with headers                     | Header-aware splitting (split on \n# )|
# | Code files                            | Function/class-aware splitting       |
