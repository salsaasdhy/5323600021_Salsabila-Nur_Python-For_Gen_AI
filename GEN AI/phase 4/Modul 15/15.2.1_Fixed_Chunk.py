# 15.2 Chunking Strategies - Strategy 1: Fixed-size character chunking
# (tanpa API key)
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
    if overlap >= chunk_size:
        raise ValueError("overlap harus lebih kecil dari chunk_size")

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
        if end == len(text):
            break
        idx += 1
        start += chunk_size - overlap
    return chunks


sample = "Large language models have changed AI. " * 20
chunks = fixed_char_chunk(sample, "doc_001", chunk_size=200, overlap=30)

print(f"Fixed chunks: {len(chunks)}")
print(f"  First: {chunks[0].text[:60]}...")
print(f"  Last:  {chunks[-1].text[:60]}...")
for c in chunks:
    print(f"  Chunk {c.chunk_index}: char {c.char_start}-{c.char_end}")
