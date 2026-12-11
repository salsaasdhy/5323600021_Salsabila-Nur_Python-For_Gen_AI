# 15.7 End-to-End RAG Pipeline
# Butuh OPENROUTER_API_KEY (embedding + rerank) dan ANTHROPIC_API_KEY (via Xkiro untuk Qwen).
import json
import os
import re
from dataclasses import dataclass

import chromadb
from anthropic import Anthropic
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

anthropic_client = Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.xkiro.com",
)


# ══════════════════════════════════════════════════════════════════════════════
# 15.2 Chunking
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split text into fixed-size character chunks with overlap."""
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        if end == len(text):
            break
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
    """Split on natural boundaries (paragraphs → sentences → words)."""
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


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Group a fixed number of sentences per chunk."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        text_chunk = " ".join(sentences[i: i + sentences_per_chunk])
        chunks.append(Chunk(text_chunk, doc_id, len(chunks), 0, len(text_chunk)))
        if i + sentences_per_chunk >= len(sentences):
            break
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# 15.3 Embedding and Indexing
# ══════════════════════════════════════════════════════════════════════════════
def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
    return all_embeddings


class RAGIndexer:
    """Builds and manages a ChromaDB collection for RAG retrieval."""

    def __init__(self, collection_name: str, persist_dir: str = "/tmp/rag_index"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self):
        return self._collection

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        """Embed and store chunks. Skips chunks already present by ID."""
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            if not self._collection.get(ids=[chunk_id])["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [c.text for _, c in new_chunks]
        self._collection.add(
            ids=[cid for cid, _ in new_chunks],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    **(extra_metadata or {}),
                }
                for _, c in new_chunks
            ],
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


# ══════════════════════════════════════════════════════════════════════════════
# 15.4 Retrieval
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """Retrieves relevant chunks from a ChromaDB collection."""

    def __init__(self, collection):
        self._collection = collection

    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []
        query_kwargs: dict = {
            "query_embeddings": [embed_texts([query])[0]],
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        results = self._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0], results["distances"][0], results["metadatas"][0]
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# 15.5 Prompt Builder
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RAGPromptBuilder:
    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""

    max_context_chars: int = 8000

    def build(self, query: str, chunks: list[RetrievedChunk], min_score: float = 0.3) -> tuple[str, str]:
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            context_parts = []
            total_chars = 0
            for i, chunk in enumerate(relevant):
                block = f"[Source {i + 1}: {chunk.doc_id}, chunk {chunk.chunk_index}]\n{chunk.text}"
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


# ══════════════════════════════════════════════════════════════════════════════
# 15.6 Reranking
# ══════════════════════════════════════════════════════════════════════════════
def llm_rerank(query: str, chunks: list[RetrievedChunk], top_k: int = 3) -> list[RetrievedChunk]:
    """Use an LLM to score each candidate chunk's relevance to the query."""
    if not chunks:
        return []

    candidate_texts = "\n\n".join(
        f"[Candidate {i + 1}]\n{chunk.text}" for i, chunk in enumerate(chunks)
    )
    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" key holding a list of integers,
one per candidate, in order.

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
    try:
        raw = json.loads(response.choices[0].message.content)
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
        if len(scores) != len(chunks):
            raise ValueError("jumlah skor tidak sama dengan jumlah kandidat")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        return chunks[:top_k]

    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0
        reranked.append(chunk)
    return reranked


def retrieve_and_rerank(
    query: str, retriever: RAGRetriever, first_pass_k: int = 10, final_k: int = 3
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


# ══════════════════════════════════════════════════════════════════════════════
# 15.7 End-to-End RAG Pipeline
# ══════════════════════════════════════════════════════════════════════════════
class RAGPipeline:
    """
    Complete RAG pipeline: index → retrieve → rerank → generate.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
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
        model: str = "qwen/qwen3.8-max:free",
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
        if model.startswith("qwen") or model.startswith("claude"):
            response = anthropic_client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            answer = response.content[0].text
        else:
            response = openai_client.chat.completions.create(
                model=model,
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


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    indexer = RAGIndexer(collection_name="modul15_pipeline")
    retriever = RAGRetriever(indexer.collection)
    pipeline = RAGPipeline(indexer, retriever, use_reranking=True, first_pass_k=6, final_k=3)

    pipeline.add_documents(
        texts=[
            """RAG has three stages. Indexing happens offline: documents are chunked,
embedded and stored in a vector database. Retrieval happens online: the query is
embedded, similar chunks are searched, reranked, and the top-k are selected.
Generation combines the system prompt, retrieved context and query for the LLM.""",
            """Common RAG failure modes include retrieval failure, context that is too long,
hallucination when the LLM ignores the context, and a stale index that has not been
updated with new documents.""",
        ],
        doc_ids=["rag_arch", "rag_failures"],
        strategy="recursive",
        chunk_size=200,
        overlap=20,
    )

    result = pipeline.query(
        "What are the failure modes of RAG?",
        model="qwen/qwen3.8-max:free",
    )

    print("Q:", result["question"])
    print("A:", result["answer"])
    print("Sources:", result["sources"])
    print("Chunks used:", result["chunks_used"])