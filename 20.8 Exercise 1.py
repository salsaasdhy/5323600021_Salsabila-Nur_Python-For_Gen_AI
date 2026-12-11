# ============================================================
# Module 20 - Evaluation & Observability
# 20.8 Exercise 1
# ------------------------------------------------------------
# Integrate the Tracer from section 20.3 into the FastAPI RAG endpoint
# from Module 19. Every request should produce a trace with separate
# spans for embedding, retrieval, reranking, and generation. Log all
# spans as JSON.
# ------------------------------------------------------------
# Jalankan: python "20.8 Exercise 1.py", lalu di /docs:
# 1) POST /v1/rag/index {"documents": [{"text": "RAG stands for Retrieval-Augmented Generation."}, {"text": "BM25 is a keyword retrieval algorithm."}]}
# 2) POST /v1/rag/query {"query": "What does RAG stand for?"}
# Setiap span tercetak di terminal sebagai satu baris JSON.
# ============================================================

import os, time, json, uuid, asyncio, logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()


# ═══════════ Dari 20.2: JSON structured logging ═══════════
import sys
from fastapi import Request, Response
from typing import Callable, Any


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for log aggregators (Datadog, CloudWatch, etc.)."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts":      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level":   record.levelname,
            "logger":  record.name,
            "msg":     record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)

        # Merge any extra fields passed via extra={}
        skip = {
            "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno",
            "funcName", "created", "msecs", "relativeCreated", "thread",
            "threadName", "processName", "process", "name", "message", "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                base[k] = v

        return json.dumps(base)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


log = logging.getLogger("ai_backend")


# ═══════════ Dari 20.3: Tracer ═══════════
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Any

log = logging.getLogger("tracer")


@dataclass
class Span:
    name:       str
    trace_id:   str
    span_id:    str            = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id:  Optional[str]  = None
    start_time: float          = field(default_factory=time.perf_counter)
    end_time:   Optional[float] = None
    attributes: dict           = field(default_factory=dict)
    events:     list[dict]     = field(default_factory=list)
    status:     str            = "ok"  # "ok" | "error"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id":    self.trace_id,
            "span_id":     self.span_id,
            "name":        self.name,
            "duration_ms": self.duration_ms,
            "status":      self.status,
            "attributes":  self.attributes,
            "events":      self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(self, name: str, trace_id: Optional[str] = None, parent_id: Optional[str] = None, **attrs):
        tid = trace_id or str(uuid.uuid4())[:8]
        span = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", str(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            log.info("Span completed", extra={"span": span.to_dict()})  # "name" bentrok dengan atribut LogRecord

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]


tracer = Tracer()  # module-level singleton


# ═══════════ Latihan: RAG endpoint (19.6) + tracing ═══════════
configure_logging("INFO")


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
    app.state.collections = {}
    yield
    await app.state.openai.close()


app = FastAPI(title="Traced RAG API", lifespan=lifespan)


class RAGRequest(BaseModel):
    query:           str = Field(..., min_length=1)
    collection_name: str = "default"
    k:               int = Field(default=5, ge=1, le=20)
    rerank_top:      int = Field(default=3, ge=1, le=10)


@app.post("/v1/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    """Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}"""
    import chromadb
    name = body.get("collection_name", "default")
    docs = body.get("documents", [])
    if not docs:
        raise HTTPException(status_code=400, detail="No documents provided.")
    if not hasattr(req.app.state, "chroma"):
        req.app.state.chroma = chromadb.Client()
    col = req.app.state.collections.setdefault(
        name, req.app.state.chroma.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}))
    texts = [d["text"] for d in docs]
    resp = await req.app.state.openai.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    col.add(
        ids=[f"{name}_{col.count() + i}" for i in range(len(texts))],
        documents=texts,
        embeddings=[e.embedding for e in sorted(resp.data, key=lambda x: x.index)],
        metadatas=[d.get("metadata") or {"source": "unknown"} for d in docs],
    )
    return {"indexed": len(texts), "total": col.count()}


async def llm_rerank_scores(client, query: str, chunks: list[str]) -> list[float]:
    """Skor relevansi 0-10 per kandidat dari LLM. Jika gagal parse → urutan asli dipertahankan."""
    candidates = "\n\n".join(f"[Candidate {i+1}]\n{c}" for i, c in enumerate(chunks))
    response = await client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": f"Score each candidate's relevance to the query on a scale of 0-10.\n"
                                        f'Return JSON: {{"scores": [one number per candidate, in order]}}\n\n'
                                        f"Query: {query}\n\nCandidates:\n{candidates}"},
        ],
    )
    try:
        scores = json.loads(response.choices[0].message.content)
        scores = scores if isinstance(scores, list) else list(scores.values())[0]
        return [float(s) for s in scores][:len(chunks)]
    except (json.JSONDecodeError, TypeError, ValueError, IndexError):
        return [float(len(chunks) - i) for i in range(len(chunks))]


@app.post("/v1/rag/query")
async def rag_query(request: RAGRequest, req: Request) -> dict:
    col = req.app.state.collections.get(request.collection_name)
    if col is None or col.count() == 0:
        raise HTTPException(status_code=404, detail=f"Collection '{request.collection_name}' not found.")

    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, query=request.query[:80]) as root:

        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as sp:
            emb = await req.app.state.openai.embeddings.create(
                model="openai/text-embedding-3-small", input=[request.query])
            q_vec = emb.data[0].embedding
            sp.set("dimensions", len(q_vec))

        with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as sp:
            res = col.query(query_embeddings=[q_vec], n_results=min(request.k, col.count()),
                            include=["documents", "distances", "metadatas"])
            chunks, dists = res["documents"][0], res["distances"][0]
            sp.set("chunks_returned", len(chunks))
            sp.set("top_score", round(1 - dists[0] / 2, 4) if dists else 0)

        with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as sp:
            scores = await llm_rerank_scores(req.app.state.openai, request.query, chunks)
            ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[: request.rerank_top]
            top_chunks = [c for c, _ in ranked]
            sp.set("kept", len(top_chunks))
            sp.set("scores", [s for _, s in ranked])

        with tracer.span("generation", trace_id=tid, parent_id=root.span_id) as sp:
            context = "\n\n---\n\n".join(top_chunks)
            response = await req.app.state.openai.chat.completions.create(
                model="openai/gpt-4o-mini",
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": "Answer using ONLY the provided context. Say so if it is insufficient."},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"},
                ],
            )
            answer = response.choices[0].message.content
            sp.set("output_tokens", response.usage.completion_tokens)
            sp.set("answer_chars", len(answer))

        root.set("chunks_used", len(top_chunks))

    return {
        "answer": answer,
        "trace_id": tid,
        "spans": [{"name": s.name, "duration_ms": s.duration_ms, "status": s.status, **s.attributes}
                  for s in tracer.get_trace(tid)],
    }


if __name__ == "__main__":
    import uvicorn
    print("Server jalan → buka http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
