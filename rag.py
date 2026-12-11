# utils/rag.py ← retrieval helpers  (tambahan: isi tidak ada di modul)
import chromadb
import streamlit as st
from utils.clients import get_openai_client


@st.cache_resource
def get_collection():
    return chromadb.Client().get_or_create_collection("pages_docs", metadata={"hnsw:space": "cosine"})


def embed(texts: list[str]) -> list[list[float]]:
    resp = get_openai_client().embeddings.create(model="openai/text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def add_text(text: str, size: int = 500, overlap: int = 50) -> int:
    chunks = [text[i:i + size] for i in range(0, len(text), size - overlap)]
    col = get_collection()
    start = col.count()
    col.add(ids=[f"c{start + i}" for i in range(len(chunks))], documents=chunks, embeddings=embed(chunks))
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=embed([query]), n_results=min(k, col.count()))
    return res["documents"][0]
