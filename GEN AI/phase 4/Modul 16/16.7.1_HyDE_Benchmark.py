# 16.7 Exercise 1: Compare Retrieval Precision@3 With and Without HyDE
# Butuh OPENROUTER_API_KEY
import os
from dataclasses import dataclass

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"

openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    response = openai_client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


def generate_hypothetical_document(query: str) -> str:
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=200,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a short, factual technical passage (3-4 sentences) that directly answers "
                    "the question. Write as an encyclopedia or documentation excerpt."
                ),
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content.strip()


CORPUS = [
    ("doc_rag", "Retrieval-Augmented Generation grounds LLM responses by retrieving external documents at inference time and injecting them into the prompt."),
    ("doc_rag", "Grounding answers in retrieved documents prevents the model from fabricating facts or hallucinating outdated claims."),
    ("doc_chunk", "Chunking splits long documents into smaller segments. Adding 10-20% overlap preserves context across boundaries."),
    ("doc_chunk", "Recursive character splitting prioritizes paragraph and sentence boundaries before falling back to word splits."),
    ("doc_vdb", "Vector databases store dense numerical embeddings and use HNSW indexes with cosine similarity for fast nearest-neighbor search."),
    ("doc_vdb", "Metadata filtering narrows the candidate pool using structured attributes before computing vector distances."),
    ("doc_rerank", "Bi-encoders embed query and document separately for speed, whereas cross-encoders and LLM rerankers score query-document pairs jointly for precision."),
    ("doc_rerank", "Two-stage retrieval fetches top-20 candidates with dense embeddings and reranks them down to the top-3."),
    ("doc_hyde", "Hypothetical Document Embeddings (HyDE) prompts an LLM to draft an idealized answer passage and embeds that passage instead of a short vague query."),
    ("doc_rrf", "Reciprocal Rank Fusion merges multiple ranked lists using 1 / (k + rank) without needing score normalization."),
]

# 10 Test Queries dengan berbagai tipe query (short/vague vs specific/direct)
TEST_QUERIES = [
    {"query": "stop AI making things up", "type": "vague/short", "relevant_doc": "doc_rag"},
    {"query": "keep sentence context when cutting text", "type": "vague/short", "relevant_doc": "doc_chunk"},
    {"query": "fast vector lookup algorithm", "type": "vague/short", "relevant_doc": "doc_vdb"},
    {"query": "why two-step search is more accurate", "type": "vague/short", "relevant_doc": "doc_rerank"},
    {"query": "bridge gap between short question and long doc", "type": "vague/short", "relevant_doc": "doc_hyde"},
    {"query": "How does RAG prevent hallucinations?", "type": "specific", "relevant_doc": "doc_rag"},
    {"query": "What is recursive character splitting?", "type": "specific", "relevant_doc": "doc_chunk"},
    {"query": "How does metadata filtering work in vector databases?", "type": "specific", "relevant_doc": "doc_vdb"},
    {"query": "Difference between bi-encoders and cross-encoders", "type": "specific", "relevant_doc": "doc_rerank"},
    {"query": "How does Reciprocal Rank Fusion combine rankings?", "type": "specific", "relevant_doc": "doc_rrf"},
]


def precision_at_k(retrieved_docs: list[str], target_doc: str, k: int = 3) -> float:
    hits = sum(1 for d in retrieved_docs[:k] if d == target_doc)
    return hits / k


if __name__ == "__main__":
    chroma = chromadb.EphemeralClient()
    collection = chroma.create_collection(name="ex16_hyde_bench", metadata={"hnsw:space": "cosine"})

    texts = [t for _, t in CORPUS]
    collection.add(
        ids=[f"c_{i}" for i in range(len(CORPUS))],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[{"doc_id": d} for d, _ in CORPUS],
    )

    k = 3
    std_scores_by_type: dict[str, list[float]] = {"vague/short": [], "specific": []}
    hyde_scores_by_type: dict[str, list[float]] = {"vague/short": [], "specific": []}

    print(f"{'#':<3} {'Type':<12} {'Std P@3':>8} {'HyDE P@3':>9}  Query")
    print("-" * 78)

    for idx, item in enumerate(TEST_QUERIES, start=1):
        q = item["query"]
        q_type = item["type"]
        target = item["relevant_doc"]

        # 1. Tanpa HyDE (embed query langsung)
        q_emb = embed_texts([q])[0]
        res_std = collection.query(query_embeddings=[q_emb], n_results=k, include=["metadatas"])
        std_docs = [m["doc_id"] for m in res_std["metadatas"][0]]
        p_std = precision_at_k(std_docs, target, k)

        # 2. Dengan HyDE (generate hypothetical doc -> embed)
        hyp = generate_hypothetical_document(q)
        h_emb = embed_texts([hyp])[0]
        res_hyde = collection.query(query_embeddings=[h_emb], n_results=k, include=["metadatas"])
        hyde_docs = [m["doc_id"] for m in res_hyde["metadatas"][0]]
        p_hyde = precision_at_k(hyde_docs, target, k)

        std_scores_by_type[q_type].append(p_std)
        hyde_scores_by_type[q_type].append(p_hyde)

        print(f"{idx:<3} {q_type:<12} {p_std:>8.3f} {p_hyde:>9.3f}  {q}")

    all_std = std_scores_by_type["vague/short"] + std_scores_by_type["specific"]
    all_hyde = hyde_scores_by_type["vague/short"] + hyde_scores_by_type["specific"]

    print("\n=== Ringkasan Precision@3 ===")
    print(f"Overall Mean   -> Tanpa HyDE: {sum(all_std)/len(all_std):.3f} | Dengan HyDE: {sum(all_hyde)/len(all_hyde):.3f}")
    for q_type in ["vague/short", "specific"]:
        s_avg = sum(std_scores_by_type[q_type]) / len(std_scores_by_type[q_type])
        h_avg = sum(hyde_scores_by_type[q_type]) / len(hyde_scores_by_type[q_type])
        print(f"Tipe {q_type:<11} -> Tanpa HyDE: {s_avg:.3f} | Dengan HyDE: {h_avg:.3f}")
    print("\nKesimpulan: Tipe query 'vague/short' paling diuntungkan oleh HyDE karena LLM memperluas")
    print("kata kunci singkat menjadi kalimat teknis lengkap yang lebih dekat dengan isi dokumen.")
