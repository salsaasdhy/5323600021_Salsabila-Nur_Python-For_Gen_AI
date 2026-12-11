# 16.1 HyDE - Hypothetical Document Embeddings (butuh OPENROUTER_API_KEY)
#
# Query yang pendek sering tidak "mirip" dengan dokumen yang panjang di ruang
# embedding. HyDE meminta LLM menulis dokumen hipotetis yang menjawab query,
# lalu dokumen hipotetis itulah yang di-embed untuk retrieval.
import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Di buku memakai Anthropic (claude-sonnet-4-5). Di sini lewat OpenRouter.
LLM_MODEL = "openai/gpt-4o-mini"

openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ── Embedding + Retriever (dari 15.3 & 15.4) ──────────────────────────────────
def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(e.embedding for e in sorted(response.data, key=lambda x: x.index))
    return all_embeddings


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
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── 16.1 HyDE ─────────────────────────────────────────────────────────────────
def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


def _to_chunks(results: dict) -> list[RetrievedChunk]:
    """Ubah hasil collection.query() menjadi list RetrievedChunk."""
    chunks = []
    for text, dist, meta in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        chunks.append(RetrievedChunk(
            text=text,
            doc_id=meta.get("doc_id", ""),
            chunk_index=meta.get("chunk_index", 0),
            score=round(1 - dist / 2, 4),
            metadata=meta,
        ))
    return chunks


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:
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

    # Embed hypothesis (dan query asli) dalam satu panggilan
    h_embedding, q_embedding = embed_texts([hypothesis, query])

    n_results = min(k, retriever._collection.count())
    include = ["documents", "distances", "metadatas"]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding], n_results=n_results, include=include
    )
    candidates = _to_chunks(h_results)

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding], n_results=n_results, include=include
        )
        candidates += _to_chunks(q_results)

    # Buang duplikat (chunk yang sama bisa muncul di kedua hasil)
    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for chunk in candidates:
        chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(chunk)

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chroma = chromadb.PersistentClient(path="/tmp/rag_index")
    collection = chroma.get_or_create_collection(
        name="modul16_hyde", metadata={"hnsw:space": "cosine"}
    )

    demo_docs = [
        ("rag_guide", 0, "Retrieval-Augmented Generation grounds LLM answers by retrieving relevant "
                         "documents at inference time and injecting them into the prompt."),
        ("rag_guide", 1, "Hallucination is reduced because the model is instructed to answer only "
                         "from the retrieved context instead of its training data."),
        ("vector_db", 0, "A vector database stores dense embeddings and returns the nearest "
                         "neighbours of a query vector using cosine similarity."),
        ("chunking", 0, "Chunk overlap of 10-20 percent keeps information that spans chunk "
                        "boundaries available to the retriever."),
        ("finetune", 0, "Fine-tuning updates model weights on a labelled dataset, which is costly "
                        "and must be repeated whenever the knowledge changes."),
    ]
    if collection.count() == 0:
        texts = [t for _, _, t in demo_docs]
        collection.add(
            ids=[f"{d}_chunk_{i}" for d, i, _ in demo_docs],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[{"doc_id": d, "chunk_index": i} for d, i, _ in demo_docs],
        )

    retriever = RAGRetriever(collection)
    query = "Why do LLMs make fewer things up with RAG?"

    print(f"Query: {query}\n")
    print("Retrieval biasa (embed query):")
    for r in retriever.retrieve(query, k=3):
        print(f"  [{r.score:.4f}] {r.doc_id}: {r.text[:70]}...")

    print("\nRetrieval HyDE (embed hipotesis + query):")
    for r in hyde_retrieve(query, retriever, k=3, use_both=True):
        print(f"  [{r.score:.4f}] {r.doc_id}: {r.text[:70]}...")
