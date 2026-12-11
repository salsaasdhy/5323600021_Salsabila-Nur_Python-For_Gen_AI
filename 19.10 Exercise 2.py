# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.10 Exercise 2
# ------------------------------------------------------------
# Implement a ConversationStore backed by SQLite that the RAG and chat
# endpoints use to persist session history. Expose GET
# /v1/sessions/{session_id} to retrieve a session's full message
# history.
# ------------------------------------------------------------
# Jalankan: python "19.10 Exercise 2.py"
# 1) POST /v1/chat {"message": "Hi, I'm Rina", "session_id": "s1"}
# 2) POST /v1/chat {"message": "What is my name?", "session_id": "s1"}
# 3) GET  /v1/sessions/s1
# ============================================================

import os, time, json, asyncio, sqlite3, uuid
from contextlib import asynccontextmanager
from typing import Optional, Literal
from fastapi import FastAPI, Request, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Inisialisasi OpenAI client menggunakan OpenRouter (chat + embedding)
    app.state.openai = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
    app.state.start_time = time.time()
    yield
    await app.state.openai.close()


# ── Auth (dari 19.5) ──────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key



# ── ConversationStore (SQLite) ────────────────────────────────────────────────
class ConversationStore:
    def __init__(self, db_path: str = "conversations.db"):
        self.db_path = db_path
        with self._conn() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts REAL NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages (session_id, id)")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def add(self, session_id: str, endpoint: str, role: str, content: str) -> None:
        with self._conn() as conn:
            conn.execute("INSERT INTO messages (session_id, endpoint, role, content, ts) VALUES (?,?,?,?,?)",
                         (session_id, endpoint, role, content, time.time()))

    def history(self, session_id: str, limit: Optional[int] = None) -> list[dict]:
        sql = "SELECT role, content, endpoint, ts FROM messages WHERE session_id=? ORDER BY id"
        with self._conn() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
        msgs = [{"role": r[0], "content": r[1], "endpoint": r[2], "ts": r[3]} for r in rows]
        return msgs[-limit:] if limit else msgs


store = ConversationStore()
app = FastAPI(title="Chat + RAG with ConversationStore", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message:    str = Field(..., min_length=1)
    session_id: Optional[str] = None


class RAGRequest(BaseModel):
    query:           str = Field(..., min_length=1)
    session_id:      Optional[str] = None
    collection_name: str = "default"
    k:               int = Field(default=3, ge=1, le=20)


@app.post("/v1/chat")
async def chat(request: ChatRequest, req: Request, api_key: str = Depends(verify_api_key)) -> dict:
    session_id = request.session_id or str(uuid.uuid4())[:8]
    history = [{"role": m["role"], "content": m["content"]} for m in store.history(session_id, limit=20)]
    messages = history + [{"role": "user", "content": request.message}]

    response = await req.app.state.openai.chat.completions.create(
        model="openai/gpt-4o-mini", max_tokens=1024, messages=messages)
    answer = response.choices[0].message.content

    store.add(session_id, "chat", "user", request.message)
    store.add(session_id, "chat", "assistant", answer)
    return {"session_id": session_id, "response": answer}


@app.post("/v1/rag/index")
async def rag_index(req: Request, body: dict, api_key: str = Depends(verify_api_key)) -> dict:
    """Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}"""
    import chromadb
    name = body.get("collection_name", "default")
    docs = body.get("documents", [])
    if not docs:
        raise HTTPException(status_code=400, detail="No documents provided.")
    if not hasattr(req.app.state, "chroma"):
        req.app.state.chroma = chromadb.Client()
    col = req.app.state.chroma.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    texts = [d["text"] for d in docs]
    resp = await req.app.state.openai.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    col.add(
        ids=[f"{name}_{col.count() + i}" for i in range(len(texts))],
        documents=texts,
        embeddings=[e.embedding for e in sorted(resp.data, key=lambda x: x.index)],
        metadatas=[d.get("metadata") or {"source": "unknown"} for d in docs],
    )
    return {"indexed": len(texts), "total": col.count()}


@app.post("/v1/rag/query")
async def rag_query(request: RAGRequest, req: Request, api_key: str = Depends(verify_api_key)) -> dict:
    session_id = request.session_id or str(uuid.uuid4())[:8]
    if not hasattr(req.app.state, "chroma"):
        raise HTTPException(status_code=404, detail="No collection indexed yet.")
    col = req.app.state.chroma.get_or_create_collection(request.collection_name)
    if col.count() == 0:
        raise HTTPException(status_code=404, detail=f"Collection '{request.collection_name}' is empty.")

    emb = await req.app.state.openai.embeddings.create(model="openai/text-embedding-3-small", input=[request.query])
    res = col.query(query_embeddings=[emb.data[0].embedding], n_results=min(request.k, col.count()))
    context = "\n\n---\n\n".join(res["documents"][0])

    history = [{"role": m["role"], "content": m["content"]} for m in store.history(session_id, limit=10)]
    messages = [{"role": "system", "content": f"Answer using ONLY this context. Say so if it is insufficient.\n\n{context}"}]
    messages += history + [{"role": "user", "content": request.query}]
    response = await req.app.state.openai.chat.completions.create(
        model="openai/gpt-4o-mini", max_tokens=1024, messages=messages)
    answer = response.choices[0].message.content

    store.add(session_id, "rag", "user", request.query)
    store.add(session_id, "rag", "assistant", answer)
    return {"session_id": session_id, "answer": answer, "chunks_used": len(res["documents"][0])}


@app.get("/v1/sessions/{session_id}")
async def get_session(session_id: str, api_key: str = Depends(verify_api_key)) -> dict:
    messages = store.history(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "message_count": len(messages), "messages": messages}


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs (Authorize → X-API-Key: dev-key-123)")
    uvicorn.run(app, host="127.0.0.1", port=8000)
