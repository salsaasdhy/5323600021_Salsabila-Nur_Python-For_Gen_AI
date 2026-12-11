# 15.8 Exercise 2: ChunkQualityScorer (Tanpa API Key, jalan lokal)
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int


@dataclass
class ScoredChunk:
    chunk: Chunk
    avg_sentence_length: float
    vocab_richness: float
    ends_cleanly: bool
    quality_score: float


class ChunkQualityScorer:
    """
    Menilai kualitas chunk berdasarkan:
    1. Rata-rata panjang kalimat (ideal: 10-25 kata per kalimat)
    2. Kekayaan kosakata / vocabulary richness (unique words / total words)
    3. Apakah chunk berakhir di akhir kalimat (bukan terpotong di tengah kalimat)
    """

    def __init__(self, ideal_sentence_len: tuple[int, int] = (10, 25)):
        self.min_len, self.max_len = ideal_sentence_len

    def score(self, chunk: Chunk) -> ScoredChunk:
        text = chunk.text.strip()
        if not text:
            return ScoredChunk(chunk, 0.0, 0.0, False, 0.0)

        # 1. Hitung kata dan vocabulary richness
        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        total_words = len(words)
        if total_words == 0:
            return ScoredChunk(chunk, 0.0, 0.0, False, 0.0)

        unique_words = len(set(words))
        vocab_richness = unique_words / total_words  # rentang [0, 1]

        # 2. Hitung rata-rata panjang kalimat
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        avg_sent_len = total_words / max(1, len(sentences))

        if self.min_len <= avg_sent_len <= self.max_len:
            sent_score = 1.0
        elif avg_sent_len < self.min_len:
            sent_score = max(0.0, avg_sent_len / self.min_len)
        else:
            # Penalti bertahap jika kalimat terlalu panjang (run-on)
            sent_score = max(0.0, 1.0 - (avg_sent_len - self.max_len) / 30.0)

        # 3. Cek apakah chunk berakhir dengan tanda baca akhir kalimat
        ends_cleanly = bool(re.search(r'[.!?]["\')\]]?$', text))
        ending_score = 1.0 if ends_cleanly else 0.0

        # Bobot gabungan: 35% panjang kalimat + 35% vocabulary richness + 30% akhir kalimat utuh
        quality_score = (0.35 * sent_score) + (0.35 * vocab_richness) + (0.30 * ending_score)

        return ScoredChunk(
            chunk=chunk,
            avg_sentence_length=round(avg_sent_len, 2),
            vocab_richness=round(vocab_richness, 4),
            ends_cleanly=ends_cleanly,
            quality_score=round(quality_score, 4),
        )

    def filter_chunks(self, chunks: list[Chunk], threshold: float = 0.60) -> list[ScoredChunk]:
        """Menilai semua chunk dan menyaring yang skornya di bawah threshold."""
        scored = [self.score(c) for c in chunks]
        return [s for s in scored if s.quality_score >= threshold]


if __name__ == "__main__":
    sample_chunks = [
        Chunk(
            text="Retrieval-Augmented Generation enhances language models by fetching relevant documents at inference time. This grounds the generated response in factual sources.",
            doc_id="doc1",
            chunk_index=0,
        ),
        Chunk(
            text="the the the data data data is is is very very",
            doc_id="doc1",
            chunk_index=1,
        ),
        Chunk(
            text="Vector databases store embeddings and allow fast nearest-neighbor search across millions of",
            doc_id="doc1",
            chunk_index=2,
        ),
        Chunk(
            text="Chunk overlap preserves semantic continuity across adjacent boundaries when splitting long technical articles into smaller segments.",
            doc_id="doc1",
            chunk_index=3,
        ),
    ]

    scorer = ChunkQualityScorer()
    print("=== Evaluasi Semua Chunks ===")
    for c in sample_chunks:
        res = scorer.score(c)
        print(
            f"[Chunk {c.chunk_index}] Score: {res.quality_score:.4f} | "
            f"AvgSentLen: {res.avg_sentence_length} | VocabRich: {res.vocab_richness:.2f} | "
            f"EndsCleanly: {res.ends_cleanly}"
        )

    threshold = 0.65
    passed = scorer.filter_chunks(sample_chunks, threshold=threshold)
    print(f"\n=== Chunks Lolos Filter (threshold >= {threshold}) ===")
    for item in passed:
        print(f"  -> Chunk {item.chunk.chunk_index} (Score: {item.quality_score:.4f}): {item.chunk.text[:65]}...")
