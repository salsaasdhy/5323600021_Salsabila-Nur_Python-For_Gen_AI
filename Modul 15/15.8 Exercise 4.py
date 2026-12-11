# ============================================================
# Module 15 - RAG Fundamentals
# 15.8 Exercise 4
# ------------------------------------------------------------
# Add query expansion to the retrieval pipeline: before embedding the
# query, use an LLM to generate 3 semantically different paraphrases of
# the query, embed all 4 versions, and merge results using reciprocal
# rank fusion.
# ============================================================


import os, json
import chromadb
from collections import defaultdict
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


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]

        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))

        return sorted(chunks, key=lambda c: c.score, reverse=True)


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


# Exercise 4 - Query expansion + Reciprocal Rank Fusion
# 1) LLM membuat 3 parafrase query  2) embed 4 versi query
# 3) retrieve untuk masing-masing  4) gabungkan dengan RRF


def expand_query(query: str, n: int = 3) -> list[str]:
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        temperature=0.7,
        max_tokens=300,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": (
                f"Generate {n} semantically different paraphrases of the user's search query. "
                "Use different wording and angles, keep the same intent and language. "
                'Return JSON: {"paraphrases": ["...", "...", "..."]}'
            )},
            {"role": "user", "content": query},
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        return [p for p in data.get("paraphrases", []) if isinstance(p, str)][:n]
    except json.JSONDecodeError:
        return []


def rrf_merge(ranked_lists: list[list[RetrievedChunk]], k: int = 60, top_n: int = 5) -> list[RetrievedChunk]:
    scores: dict[str, float] = defaultdict(float)
    lookup: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            cid = f"{chunk.doc_id}_{chunk.chunk_index}"
            scores[cid] += 1.0 / (k + rank)
            lookup[cid] = chunk
    merged = []
    for cid in sorted(scores, key=scores.get, reverse=True)[:top_n]:
        c = lookup[cid]
        merged.append(RetrievedChunk(c.text, c.doc_id, c.chunk_index, round(scores[cid], 6), c.metadata))
    return merged


def expanded_retrieve(query: str, retriever: RAGRetriever, k: int = 5, top_n: int = 3) -> tuple[list[str], list[RetrievedChunk]]:
    queries = [query] + expand_query(query)
    ranked_lists = [retriever.retrieve(q, k=k) for q in queries]
    return queries, rrf_merge(ranked_lists, top_n=top_n)


if __name__ == "__main__":
    indexer = RAGIndexer("module15_expansion", persist_dir="./rag_index")
    for doc_id, text in CORPUS.items():
        indexer.index_chunks(recursive_split(text, doc_id, chunk_size=300, overlap=40))
    retriever = RAGRetriever(indexer._collection)

    p_plain, p_expanded = [], []
    for query, relevant in LABELLED_QUERIES[:5]:
        plain = retriever.retrieve(query, k=3)
        queries, fused = expanded_retrieve(query, retriever, k=5, top_n=3)

        p_plain.append(precision_at_k([c.doc_id for c in plain], relevant))
        p_expanded.append(precision_at_k([c.doc_id for c in fused], relevant))

        print("\n========== QUERY ==========")
        print(f"Asli      : {query}")
        for i, q in enumerate(queries[1:], 1):
            print(f"Parafrase {i}: {q}")
        print("Hasil RRF :")
        for c in fused:
            print(f"  [{c.score:.6f}] {c.doc_id}#{c.chunk_index}: {c.text[:70]}...")

    print("\n========== RINGKASAN (5 query) ==========")
    print(f"Precision@3 tanpa expansion : {sum(p_plain)/len(p_plain):.3f}")
    print(f"Precision@3 dengan expansion: {sum(p_expanded)/len(p_expanded):.3f}")
