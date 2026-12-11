# ============================================================
# Module 16 - Advanced RAG Patterns
# 16.7 Exercise 3
# ------------------------------------------------------------
# Implement RRF to merge results from: (a) BM25 retrieval, (b) dense
# retrieval with text-embedding-3-small, and (c) HyDE retrieval. Compare
# RRF against each individual method using Precision@3.
# ============================================================


import os, re
import numpy as np
from collections import defaultdict
from rank_bm25 import BM25Okapi
from openai import OpenAI
from dataclasses import dataclass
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


def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=300,
        messages=[
            {"role": "system", "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content."""},
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding], n_results=k,
        include=["documents", "distances", "metadatas"]
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text, doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4), metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding], n_results=k,
            include=["documents", "distances", "metadatas"]
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text, doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4), metadata=meta,
                ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


# ── Pencarian cosine sederhana dengan numpy ─────────────────
def cosine_top_k(query_vec: list[float], matrix: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Kembalikan (index, skor) top-k berdasarkan cosine similarity."""
    q = np.array(query_vec, dtype=np.float32)
    q = q / (np.linalg.norm(q) or 1.0)
    m = matrix / np.where(np.linalg.norm(matrix, axis=1, keepdims=True) == 0, 1,
                          np.linalg.norm(matrix, axis=1, keepdims=True))
    scores = m @ q
    idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in idx]


# ── Korpus latihan (5 dokumen) + 10 query berlabel ──────────
CORPUS = {
    "kopi_nusantara": (
        "Indonesia adalah salah satu produsen kopi terbesar di dunia. Dua jenis utama yang ditanam adalah "
        "arabika dan robusta. Arabika tumbuh di dataran tinggi di atas 1.000 meter, sedangkan robusta lebih "
        "tahan panas dan banyak ditanam di dataran rendah seperti Lampung.\n\n"
        "Kopi Gayo dari dataran tinggi Aceh Tengah adalah arabika yang terkenal dengan rasa kompleks dan "
        "keasaman rendah. Kopi Toraja dari Sulawesi Selatan dan Kopi Kintamani dari Bali juga dikenal luas. "
        "Kopi Kintamani memiliki rasa buah jeruk karena ditanam berdampingan dengan pohon jeruk.\n\n"
        "Banyak kopi Indonesia diolah dengan proses giling basah (wet-hulled). Kulit tanduk biji dikupas "
        "saat kadar air masih tinggi, sekitar 30 sampai 35 persen, sehingga menghasilkan body tebal dan rasa "
        "earthy yang khas. Kopi luwak berasal dari biji yang dimakan dan dikeluarkan oleh luwak."
    ),
    "borobudur": (
        "Candi Borobudur di Magelang, Jawa Tengah, adalah candi Buddha terbesar di dunia. Candi ini dibangun "
        "pada abad ke-9 pada masa Dinasti Syailendra.\n\n"
        "Struktur Borobudur terdiri atas tiga tingkatan kosmologi Buddha: Kamadhatu (dunia nafsu), Rupadhatu "
        "(dunia berwujud), dan Arupadhatu (dunia tak berwujud). Candi ini memiliki 2.672 panel relief dan "
        "504 arca Buddha. Di bagian atas terdapat 72 stupa berlubang yang masing-masing berisi arca Buddha, "
        "mengelilingi satu stupa induk di puncak.\n\n"
        "Borobudur sempat terkubur abu vulkanik dan hutan selama berabad-abad. Thomas Stamford Raffles "
        "menemukan kembali candi ini pada tahun 1814. Restorasi besar dilakukan bersama UNESCO pada tahun "
        "1975 hingga 1982, dan Borobudur ditetapkan sebagai Situs Warisan Dunia pada tahun 1991."
    ),
    "python_dasar": (
        "Python adalah bahasa pemrograman tingkat tinggi yang diciptakan oleh Guido van Rossum dan pertama "
        "kali dirilis pada tahun 1991. Python terkenal karena sintaksnya yang mudah dibaca.\n\n"
        "Blok kode di Python ditentukan oleh indentasi, bukan kurung kurawal. Struktur data bawaan yang "
        "paling sering dipakai adalah list, tuple, dictionary, dan set. Panduan gaya penulisan kode resmi "
        "Python disebut PEP 8.\n\n"
        "Paket pihak ketiga dipasang dengan pip. Untuk memisahkan dependensi antarproyek, programmer membuat "
        "virtual environment dengan perintah python -m venv .venv, lalu mengaktifkannya sebelum memasang "
        "paket. Dengan begitu setiap proyek memiliki versi pustaka masing-masing tanpa saling bentrok."
    ),
    "energi_surya": (
        "Pembangkit Listrik Tenaga Surya (PLTS) mengubah cahaya matahari menjadi listrik menggunakan panel "
        "fotovoltaik. Panel surya komersial saat ini memiliki efisiensi sekitar 15 sampai 22 persen.\n\n"
        "Listrik yang dihasilkan panel berupa arus searah (DC), sehingga dibutuhkan inverter untuk "
        "mengubahnya menjadi arus bolak-balik (AC) yang dipakai peralatan rumah tangga. PLTS atap memungkinkan "
        "rumah dan gedung memasang panel di atap mereka sendiri.\n\n"
        "PLTS Terapung Cirata di Jawa Barat dipasang di atas permukaan waduk Cirata dan berkapasitas "
        "145 MWac, menjadikannya PLTS terapung terbesar di Asia Tenggara saat diresmikan pada tahun 2023. "
        "Memasang panel di atas air membantu mendinginkan panel dan menghemat lahan."
    ),
    "batik": (
        "Batik adalah kain bergambar yang dibuat dengan teknik perintang warna menggunakan malam atau lilin. "
        "UNESCO menetapkan batik Indonesia sebagai Warisan Kemanusiaan untuk Budaya Lisan dan Nonbendawi "
        "pada 2 Oktober 2009, sehingga tanggal itu diperingati sebagai Hari Batik Nasional.\n\n"
        "Batik tulis dibuat dengan canting, alat kecil bercorong tembaga untuk menorehkan malam cair pada "
        "kain. Batik cap menggunakan stempel tembaga sehingga lebih cepat diproduksi. Kain bermotif batik "
        "yang dicetak mesin sebenarnya disebut tekstil bermotif batik, bukan batik.\n\n"
        "Motif terkenal antara lain parang, kawung, dan mega mendung. Sentra batik tersebar di Pekalongan, "
        "Solo, Yogyakarta, dan Cirebon."
    ),
}

LABELLED_QUERIES = [
    ("Berapa jumlah stupa berlubang di candi Buddha terbesar?", "borobudur"),
    ("Siapa yang menemukan kembali Borobudur?", "borobudur"),
    ("Kopi dari dataran tinggi Gayo itu jenis apa?", "kopi_nusantara"),
    ("Apa itu proses giling basah?", "kopi_nusantara"),
    ("Bagaimana membuat lingkungan terisolasi untuk proyek Python?", "python_dasar"),
    ("Siapa pencipta bahasa pemrograman Python?", "python_dasar"),
    ("Berapa efisiensi panel surya?", "energi_surya"),
    ("PLTS terapung terbesar ada di mana?", "energi_surya"),
    ("Kapan Hari Batik Nasional diperingati?", "batik"),
    ("Alat apa yang dipakai untuk menorehkan lilin pada kain?", "batik"),
]


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_id: str, k: int = 3) -> float:
    """Precision@k = proporsi top-k hasil yang berasal dari dokumen relevan."""
    top = retrieved_doc_ids[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d == relevant_doc_id) / k

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 3 - RRF gabungan BM25 + dense + HyDE, dibandingkan dengan tiap metode


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(ranked_lists: list[list[int]], k: int = 60, top_n: int = 3) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top_n]


if __name__ == "__main__":
    chunks: list[Chunk] = []
    for doc_id, text in CORPUS.items():
        chunks.extend(recursive_split(text, doc_id, chunk_size=300, overlap=40))
    print(f"Terindeks {len(chunks)} chunk.")

    # (a) BM25
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
    # (b) dense
    matrix = np.array(embed_texts([c.text for c in chunks]), dtype=np.float32)

    queries = [q for q, _ in LABELLED_QUERIES]
    q_vecs = embed_texts(queries)
    # (c) HyDE
    h_vecs = embed_texts([generate_hypothetical_document(q) for q in queries])

    K_FIRST = 10  # panjang tiap ranked list sebelum digabung
    totals = {"BM25": [], "Dense": [], "HyDE": [], "RRF": []}

    print("\n========== HASIL PER QUERY (P@3) ==========")
    print(f"{'query':<52}{'BM25':>7}{'Dense':>7}{'HyDE':>7}{'RRF':>7}")
    for (query, relevant), q_vec, h_vec in zip(LABELLED_QUERIES, q_vecs, h_vecs):
        bm25_rank = list(np.argsort(bm25.get_scores(tokenize(query)))[::-1][:K_FIRST])
        dense_rank = [i for i, _ in cosine_top_k(q_vec, matrix, k=K_FIRST)]
        hyde_rank = [i for i, _ in cosine_top_k(h_vec, matrix, k=K_FIRST)]
        fused = rrf([bm25_rank, dense_rank, hyde_rank], k=60, top_n=3)

        row = {}
        for name, ranking in (("BM25", bm25_rank), ("Dense", dense_rank), ("HyDE", hyde_rank), ("RRF", fused)):
            p = precision_at_k([chunks[int(i)].doc_id for i in ranking], relevant, k=3)
            totals[name].append(p)
            row[name] = p
        print(f"{query[:50]:<52}{row['BM25']:>7.2f}{row['Dense']:>7.2f}{row['HyDE']:>7.2f}{row['RRF']:>7.2f}")

    print("\n========== RINGKASAN Precision@3 ==========")
    for name, vals in totals.items():
        print(f"{name:<6}: {sum(vals)/len(vals):.3f}")
    best = max(totals, key=lambda n: sum(totals[n]))
    print(f"\nMetode terbaik pada korpus ini: {best}")
