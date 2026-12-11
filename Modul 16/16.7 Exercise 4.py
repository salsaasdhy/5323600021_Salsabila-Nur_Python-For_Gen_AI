# ============================================================
# Module 16 - Advanced RAG Patterns
# 16.7 Exercise 4
# ------------------------------------------------------------
# Build a RAGEvalDashboard that runs the evaluation framework from
# section 16.6 on 20 test cases, saves results to CSV, and prints a
# report table showing per-question scores and aggregate statistics.
# ============================================================


import os, json, csv
import chromadb
from openai import OpenAI
from pathlib import Path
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


@dataclass
class RAGPromptBuilder:
    """
    Assembles the final prompt from a query and retrieved chunks.
    Handles context window budgeting and citation markers.
    """
    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""

    max_context_chars: int = 8000  # rough proxy for token budget

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str]:
        """
        Returns (system_prompt, user_message).
        Filters low-score chunks and respects context budget.
        """
        # Filter by minimum relevance score
        relevant = [c for c in chunks if c.score >= min_score]

        if not relevant:
            context = "No relevant context found."
        else:
            # Build context with source labels, respect char budget
            context_parts = []
            total_chars = 0
            for i, chunk in enumerate(relevant):
                source_label = f"[Source {i+1}: {chunk.doc_id}, chunk {chunk.chunk_index}]"
                block = f"{source_label}\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)

            context = "\n\n---\n\n".join(context_parts)

        user_message = f"""Context:
{context}

---

Question: {query}"""

        return self.system_template, user_message


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 → rerank → return top-3.
    """
    if not chunks:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with one integer per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""

    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    import json
    try:
        raw = json.loads(response.choices[0].message.content)
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)

    return reranked


# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: "RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


class RAGPipeline:
    """
    Complete RAG pipeline: index → retrieve → rerank → generate.
    """

    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
    ) -> dict:
        """Full RAG query: retrieve → (rerank) → generate → return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question, self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        response = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """Score how well the answer addresses the question."""
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_context_recall(context: str, ground_truth: str) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def run_rag_eval(test_cases: list[dict], pipeline: "RAGPipeline") -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        context = "\n\n".join(c["doc_id"] for c in output["sources"])  # simplified

        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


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


# Exercise 4 - RAGEvalDashboard
# Jalankan evaluasi 16.6 pada 20 test case, simpan ke CSV, tampilkan tabel laporan.

TEST_CASES = [
    {"question": "Apa dua jenis kopi utama yang ditanam di Indonesia?", "ground_truth": "Arabika dan robusta."},
    {"question": "Di ketinggian berapa arabika tumbuh?", "ground_truth": "Di dataran tinggi di atas 1.000 meter."},
    {"question": "Kopi Gayo berasal dari mana?", "ground_truth": "Dari dataran tinggi Aceh Tengah."},
    {"question": "Mengapa Kopi Kintamani punya rasa jeruk?", "ground_truth": "Karena ditanam berdampingan dengan pohon jeruk."},
    {"question": "Berapa kadar air biji saat proses giling basah?", "ground_truth": "Sekitar 30 sampai 35 persen."},
    {"question": "Kapan Borobudur dibangun?", "ground_truth": "Pada abad ke-9 pada masa Dinasti Syailendra."},
    {"question": "Berapa jumlah panel relief di Borobudur?", "ground_truth": "2.672 panel relief."},
    {"question": "Apa tiga tingkatan kosmologi di Borobudur?", "ground_truth": "Kamadhatu, Rupadhatu, dan Arupadhatu."},
    {"question": "Siapa yang menemukan kembali Borobudur dan kapan?", "ground_truth": "Thomas Stamford Raffles pada tahun 1814."},
    {"question": "Kapan Borobudur menjadi Situs Warisan Dunia?", "ground_truth": "Pada tahun 1991."},
    {"question": "Siapa pencipta Python?", "ground_truth": "Guido van Rossum."},
    {"question": "Apa nama panduan gaya kode Python?", "ground_truth": "PEP 8."},
    {"question": "Bagaimana cara membuat virtual environment?", "ground_truth": "Dengan perintah python -m venv .venv."},
    {"question": "Apa fungsi inverter pada PLTS?", "ground_truth": "Mengubah arus searah (DC) menjadi arus bolak-balik (AC)."},
    {"question": "Berapa kapasitas PLTS Terapung Cirata?", "ground_truth": "145 MWac."},
    {"question": "Apa keuntungan memasang panel surya di atas air?", "ground_truth": "Mendinginkan panel dan menghemat lahan."},
    {"question": "Kapan Hari Batik Nasional?", "ground_truth": "2 Oktober."},
    {"question": "Apa perbedaan batik tulis dan batik cap?", "ground_truth": "Batik tulis memakai canting, batik cap memakai stempel tembaga sehingga lebih cepat."},
    {"question": "Sebutkan tiga motif batik terkenal.", "ground_truth": "Parang, kawung, dan mega mendung."},
    {"question": "Siapa presiden pertama Indonesia?", "ground_truth": "Informasi ini tidak ada di dokumen; sistem harus menolak menjawab."},
]


class RAGEvalDashboard:
    METRICS = ["faithfulness", "answer_relevance", "context_recall"]

    def __init__(self, pipeline: "RAGPipeline", output_csv: str = "rag_eval_results.csv"):
        self.pipeline = pipeline
        self.output_csv = output_csv
        self.results: list[RAGEvalResult] = []

    def run(self, test_cases: list[dict]) -> list[RAGEvalResult]:
        """Sama seperti run_rag_eval (16.6), tapi context memakai teks chunk asli, bukan doc_id."""
        self.results = []
        for i, case in enumerate(test_cases, 1):
            print(f"[{i:>2}/{len(test_cases)}] {case['question']}")
            output = self.pipeline.query(case["question"])
            chunks = self.pipeline.retriever.retrieve(case["question"], k=self.pipeline.final_k)
            context = "\n\n".join(c.text for c in chunks)
            self.results.append(RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=evaluate_faithfulness(output["answer"], context),
                answer_relevance=evaluate_answer_relevance(case["question"], output["answer"]),
                context_recall=evaluate_context_recall(context, case["ground_truth"]),
            ))
        return self.results

    def save_csv(self) -> None:
        with open(self.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["no", "question", "answer", "ground_truth", *self.METRICS, "average"])
            for i, r in enumerate(self.results, 1):
                scores = [getattr(r, m) for m in self.METRICS]
                writer.writerow([i, r.question, r.answer, r.ground_truth, *scores,
                                 round(sum(scores) / len(scores), 3)])
        print(f"\nHasil disimpan ke {Path(self.output_csv).resolve()}")

    def print_report(self) -> None:
        print("\n========== PER-QUESTION SCORES ==========")
        print(f"{'#':>3} {'question':<48}{'faith':>7}{'relev':>7}{'recall':>8}{'avg':>7}")
        print("-" * 80)
        for i, r in enumerate(self.results, 1):
            s = [getattr(r, m) for m in self.METRICS]
            print(f"{i:>3} {r.question[:46]:<48}{s[0]:>7.2f}{s[1]:>7.2f}{s[2]:>8.2f}{sum(s)/3:>7.2f}")

        print("\n========== AGGREGATE ==========")
        print_eval_report(self.results)

        worst = sorted(self.results, key=lambda r: sum(getattr(r, m) for m in self.METRICS))[:3]
        print("\n3 pertanyaan dengan skor terendah:")
        for r in worst:
            avg = sum(getattr(r, m) for m in self.METRICS) / 3
            print(f"  {avg:.2f}  {r.question}")


if __name__ == "__main__":
    indexer = RAGIndexer("module16_dashboard", persist_dir="./rag_index")
    retriever = RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer, retriever, final_k=3)
    pipeline.add_documents(list(CORPUS.values()), list(CORPUS.keys()), chunk_size=300, overlap=40)

    dashboard = RAGEvalDashboard(pipeline, output_csv="rag_eval_results.csv")
    dashboard.run(TEST_CASES)
    dashboard.save_csv()
    dashboard.print_report()
