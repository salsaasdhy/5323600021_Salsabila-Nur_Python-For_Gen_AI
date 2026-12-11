# ============================================================
# Module 15 - RAG Fundamentals
# 15.8 Exercise 2
# ------------------------------------------------------------
# Implement a ChunkQualityScorer that rates chunks on: average sentence
# length, vocabulary richness (unique words / total words), and whether
# the chunk ends mid-sentence. Filter out chunks scoring below a
# threshold.
# ============================================================


import re
from dataclasses import dataclass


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

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 2 - ChunkQualityScorer
# Menilai chunk dari: rata-rata panjang kalimat, kekayaan kosakata,
# dan apakah chunk terpotong di tengah kalimat. Chunk di bawah threshold dibuang.


@dataclass
class ChunkQuality:
    chunk: Chunk
    avg_sentence_len: float
    vocab_richness: float
    ends_mid_sentence: bool
    score: float


class ChunkQualityScorer:
    def __init__(self, ideal_min_words: int = 8, ideal_max_words: int = 30, threshold: float = 0.5,
                 weights: tuple[float, float, float] = (0.4, 0.3, 0.3)):
        self.ideal_min = ideal_min_words
        self.ideal_max = ideal_max_words
        self.threshold = threshold
        self.w_len, self.w_vocab, self.w_end = weights

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]

    @staticmethod
    def _words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _length_score(self, avg_len: float) -> float:
        """1.0 jika rata-rata panjang kalimat di rentang ideal, turun linear di luar rentang."""
        if self.ideal_min <= avg_len <= self.ideal_max:
            return 1.0
        if avg_len < self.ideal_min:
            return max(0.0, avg_len / self.ideal_min)
        return max(0.0, 1 - (avg_len - self.ideal_max) / self.ideal_max)

    def score(self, chunk: Chunk) -> ChunkQuality:
        sentences = self._sentences(chunk.text)
        words = self._words(chunk.text)

        avg_len = (len(words) / len(sentences)) if sentences else 0.0
        richness = (len(set(words)) / len(words)) if words else 0.0
        ends_mid = not chunk.text.rstrip().endswith((".", "!", "?", '"', "'", ")"))

        total = (
            self.w_len * self._length_score(avg_len)
            + self.w_vocab * richness
            + self.w_end * (0.0 if ends_mid else 1.0)
        )
        return ChunkQuality(chunk, round(avg_len, 2), round(richness, 3), ends_mid, round(total, 3))

    def filter(self, chunks: list[Chunk]) -> tuple[list[ChunkQuality], list[ChunkQuality]]:
        """Kembalikan (lolos, dibuang)."""
        scored = [self.score(c) for c in chunks]
        kept = [q for q in scored if q.score >= self.threshold]
        dropped = [q for q in scored if q.score < self.threshold]
        return kept, dropped


if __name__ == "__main__":
    text = (
        "RAG stands for Retrieval-Augmented Generation. It combines a retriever and a generator. "
        "The retriever finds relevant documents from a knowledge base. The generator uses those documents "
        "to produce a grounded answer. There are three main variants of RAG: naive RAG, advanced RAG, "
        "and modular RAG. Each offers different trade-offs in complexity and quality. "
        "data data data data data data data data data data data data data data data"
    )
    # fixed-size sengaja dipakai supaya ada chunk yang terpotong di tengah kalimat
    chunks = fixed_char_chunk(text, "demo", chunk_size=120, overlap=0)
    chunks += sentence_chunk(text, "demo_sentence", sentences_per_chunk=2, overlap_sentences=0)

    scorer = ChunkQualityScorer(threshold=0.6)
    kept, dropped = scorer.filter(chunks)

    print("\n========== HASIL PENILAIAN CHUNK ==========")
    print(f"{'doc':<14}{'idx':>4}{'avg_len':>9}{'vocab':>8}{'mid?':>6}{'score':>8}  teks")
    for q in sorted(kept + dropped, key=lambda q: -q.score):
        print(f"{q.chunk.doc_id:<14}{q.chunk.chunk_index:>4}{q.avg_sentence_len:>9}{q.vocab_richness:>8}"
              f"{str(q.ends_mid_sentence):>6}{q.score:>8}  {q.chunk.text[:45]!r}")

    print(f"\nLolos  : {len(kept)} chunk")
    print(f"Dibuang: {len(dropped)} chunk (score < {scorer.threshold})")
