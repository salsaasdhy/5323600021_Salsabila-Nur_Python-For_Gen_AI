# ============================================================
# Module 18 - Building AI Apps with Streamlit
# 18.7 Exercise 4
# ------------------------------------------------------------
# Add usage analytics to the RAG chat app: track total queries, total
# tokens used, and average retrieval latency per session. Display a live
# metrics dashboard in the sidebar using st.metric.
# ------------------------------------------------------------
# Jalankan: streamlit run "18.7 Exercise 4.py"
# Token diambil dari usage yang dikirim OpenRouter di akhir stream.
# ============================================================

import streamlit as st
import chromadb
import numpy as np
import tempfile, os, re, json, time
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents")


# ── Clients ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_clients():
    # Inisialisasi OpenAI client menggunakan OpenRouter (chat + embedding)
    oai_client = OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
    return oai_client


@st.cache_resource
def get_vector_store():
    client = chromadb.Client()
    return client.get_or_create_collection(
        "uploaded_docs", metadata={"hnsw:space": "cosine"}
    )


oai_client = get_clients()
collection = get_vector_store()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:      st.session_state.messages = []
if "indexed_files" not in st.session_state: st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:   st.session_state.doc_counter = 0
if "analytics" not in st.session_state:
    st.session_state.analytics = {"queries": 0, "input_tokens": 0, "output_tokens": 0, "retrieval_ms": []}



# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = oai_client.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    doc_id = f"doc_{st.session_state.doc_counter}"
    st.session_state.doc_counter += 1
    collection.add(
        ids        = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents  = chunks,
        embeddings = embeddings,
        metadatas  = [{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    if collection.count() == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas"],
    )
    return results["documents"][0]


# ── Sidebar: file upload ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                st.session_state.indexed_files.append(file.name)
                st.success(f"{file.name}: {n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)
    if st.button("Clear all"):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.rerun()

    # ── Usage analytics (diisi di akhir script supaya selalu terbaru) ──
    st.divider()
    st.header("📈 Session Analytics")
    m_queries, m_tokens = st.columns(2)
    m_latency, m_out = st.columns(2)
    metric_slots = {"queries": m_queries.empty(), "tokens": m_tokens.empty(),
                    "latency": m_latency.empty(), "out": m_out.empty()}

# ── Main chat ─────────────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st.container(), None)  # st.container(): modul `st` tidak bisa dipakai dengan "with"

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Retrieve context (diukur latensinya)
        t0 = time.perf_counter()
        chunks = retrieve(user_input, k=k)
        st.session_state.analytics["retrieval_ms"].append((time.perf_counter() - t0) * 1000)
        context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."

        if show_src and col_context:
            with col_context:
                st.subheader("Retrieved context")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.caption(chunk[:300])

        system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

        usage = {}

        def stream_tokens():
            stream = oai_client.chat.completions.create(
                model="openai/gpt-4o-mini",
                max_tokens=1024,
                messages=[{"role": "system", "content": system}] + st.session_state.messages,
                stream=True,
                stream_options={"include_usage": True},   # chunk terakhir berisi jumlah token
            )
            for chunk in stream:
                if chunk.usage:
                    usage["input"] = chunk.usage.prompt_tokens
                    usage["output"] = chunk.usage.completion_tokens
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        with st.chat_message("assistant"):
            reply = st.write_stream(stream_tokens())

        st.session_state.messages.append({"role": "assistant", "content": reply})

        a = st.session_state.analytics
        a["queries"] += 1
        a["input_tokens"] += usage.get("input", 0)
        a["output_tokens"] += usage.get("output", 0)

# ── Render metrics ────────────────────────────────────────────────────────────
a = st.session_state.analytics
avg_ms = sum(a["retrieval_ms"]) / len(a["retrieval_ms"]) if a["retrieval_ms"] else 0.0
metric_slots["queries"].metric("Total queries", a["queries"])
metric_slots["tokens"].metric("Total tokens", f"{a['input_tokens'] + a['output_tokens']:,}")
metric_slots["latency"].metric("Avg retrieval", f"{avg_ms:.0f} ms")
metric_slots["out"].metric("Output tokens", f"{a['output_tokens']:,}")
