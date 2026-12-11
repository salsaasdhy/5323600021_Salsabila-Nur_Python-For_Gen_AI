# 15.8 Exercise 3: Compare Chunk Sizes (256, 512, 1024) dengan Precision@3
# Butuh OPENROUTER_API_KEY
import os
from dataclasses import dataclass

import chromadb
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


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int


def recursive_split(text: str, doc_id: str, chunk_size: int, overlap: int) -> list[Chunk]:
    separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(txt: str, seps: list[str]) -> list[str]:
        if not seps or len(txt) <= chunk_size:
            return [txt]
        sep = seps[0]
        parts = txt.split(sep) if sep else list(txt)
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
    chunks: list[Chunk] = []
    for i, raw in enumerate(raw_chunks):
        chunk_text = raw
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk_text = suffix + raw
        chunks.append(Chunk(chunk_text, doc_id, i))
    return chunks


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    response = openai_client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


# 5-Document Corpus
CORPUS = {
    "doc_rag": (
        "Retrieval-Augmented Generation (RAG) is a technique that connects LLMs to external knowledge bases. "
        "Instead of relying solely on parametric weights learned during training, RAG retrieves relevant documents "
        "at inference time and injects them into the context window. This architecture significantly reduces "
        "hallucinations and allows models to answer questions about private or up-to-date information without retraining."
    ),
    "doc_chunking": (
        "Chunking is the process of breaking large documents into smaller segments before embedding. "
        "Fixed-size chunking splits text every N characters, which is fast but often cuts sentences in half. "
        "Recursive character splitting tries natural boundaries like paragraphs and sentences first. "
        "Adding a 10% to 20% overlap between consecutive chunks prevents context loss across boundaries."
    ),
    "doc_vectordb": (
        "Vector databases such as ChromaDB, Pinecone, and Weaviate store high-dimensional embedding vectors "
        "and build approximate nearest neighbor (ANN) indexes like HNSW for fast similarity search. "
        "Cosine similarity measures the cosine of the angle between two vectors, making it invariant to vector magnitude. "
        "Metadata filtering lets applications narrow search spaces before computing vector distances."
    ),
    "doc_reranking": (
        "Bi-encoder embedding models encode queries and documents independently, enabling fast retrieval over millions "
        "of vectors, but they miss fine-grained token-level interactions. Cross-encoders and LLM rerankers process "
        "the query and candidate document together, yielding much higher relevance accuracy. A common two-stage "
        "pattern retrieves top-20 candidates with embeddings and reranks them down to the top-3."
    ),
    "doc_eval": (
        "Evaluating a RAG pipeline requires measuring both retrieval quality and generation faithfulness. "
        "Precision@k measures the fraction of top-k retrieved chunks that are actually relevant to the query. "
        "Recall@k measures how many of all relevant chunks were successfully retrieved. "
        "Mean Reciprocal Rank (MRR) rewards systems that place the first relevant document at rank 1."
    ),
}

# 10 Hand-Labelled Query-Answer/Relevant-Doc Pairs
EVAL_DATASET = [
    {"query": "How does RAG reduce LLM hallucinations?", "relevant_doc": "doc_rag"},
    {"query": "Why do we need overlap when splitting documents?", "relevant_doc": "doc_chunking"},
    {"query": "What index algorithm do vector databases use for fast search?", "relevant_doc": "doc_vectordb"},
    {"query": "Why are cross-encoders more accurate than bi-encoders?", "relevant_doc": "doc_reranking"},
    {"query": "What metric measures the proportion of relevant items in top-k results?", "relevant_doc": "doc_eval"},
    {"query": "How can an LLM answer questions on private company data without fine-tuning?", "relevant_doc": "doc_rag"},
    {"query": "What is the drawback of fixed-size character splitting?", "relevant_doc": "doc_chunking"},
    {"query": "Why is cosine similarity unaffected by vector length?", "relevant_doc": "doc_vectordb"},
    {"query": "Describe the two-stage retrieval and reranking workflow.", "relevant_doc": "doc_reranking"},
    {"query": "What does Mean Reciprocal Rank evaluate?", "relevant_doc": "doc_eval"},
]


def evaluate_chunk_size(chunk_size: int, k: int = 3) -> float:
    overlap = int(chunk_size * 0.15)
    client = chromadb.EphemeralClient()  # In-memory bersih untuk tiap eksperimen
    collection = client.create_collection(
        name=f"bench_{chunk_size}",
        metadata={"hnsw:space": "cosine"},
    )

    all_chunks: list[Chunk] = []
    for doc_id, text in CORPUS.items():
        all_chunks.extend(recursive_split(text, doc_id, chunk_size=chunk_size, overlap=overlap))

    texts = [c.text for c in all_chunks]
    collection.add(
        ids=[f"{c.doc_id}_{c.chunk_index}" for c in all_chunks],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[{"doc_id": c.doc_id} for c in all_chunks],
    )

    queries = [item["query"] for item in EVAL_DATASET]
    q_embeddings = embed_texts(queries)

    precisions: list[float] = []
    for item, q_emb in zip(EVAL_DATASET, q_embeddings):
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=min(k, collection.count()),
            include=["metadatas"],
        )
        retrieved_docs = [m["doc_id"] for m in res["metadatas"][0]]
        hits = sum(1 for d in retrieved_docs if d == item["relevant_doc"])
        precisions.append(hits / k)

    avg_p_at_k = sum(precisions) / len(precisions)
    print(f"Chunk Size: {chunk_size:4d} chars | Total Chunks: {len(all_chunks):2d} | Precision@{k}: {avg_p_at_k:.4f}")
    return avg_p_at_k


if __name__ == "__main__":
    print("=== Benchmark Ukuran Chunk (Precision@3 pada 10 Query) ===")
    for size in [256, 512, 1024]:
        evaluate_chunk_size(chunk_size=size, k=3)
