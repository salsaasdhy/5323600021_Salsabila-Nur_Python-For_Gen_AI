# ============================================================
# Module 20 - Evaluation & Observability
# 20.3 Request Tracing
# ------------------------------------------------------------
# Jalankan: python "20.3 Request Tracing.py"
# ============================================================

import time, uuid, json, logging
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


# Usage in a RAG request:
def traced_rag_query(question: str, retriever, generator) -> dict:
    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, question=question[:80]) as root:

        with tracer.span("retrieve", trace_id=tid, parent_id=root.span_id) as ret:
            chunks = retriever.retrieve(question, k=5)
            ret.set("chunks_returned", len(chunks))
            ret.set("top_score", chunks[0].score if chunks else 0)

        with tracer.span("generate", trace_id=tid, parent_id=root.span_id) as gen:
            answer = generator(question, chunks)
            gen.set("answer_chars", len(answer))

        root.set("total_chunks", len(chunks))
    return {"answer": answer, "trace_id": tid}


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


@dataclass
class DemoChunk:
    text: str
    score: float


class KeywordRetriever:
    """Retriever sederhana berbasis kata kunci (pengganti vector DB untuk demo)."""
    DOCS = [
        "RAG stands for Retrieval-Augmented Generation.",
        "Tracing records timing for each step of a request: retrieval, rerank, generation.",
        "Structured logs are emitted as single-line JSON.",
    ]

    def retrieve(self, question: str, k: int = 5) -> list[DemoChunk]:
        q = set(question.lower().split())
        scored = [DemoChunk(d, len(q & set(d.lower().split())) / max(len(q), 1)) for d in self.DOCS]
        return sorted(scored, key=lambda c: c.score, reverse=True)[:k]


def generator(question: str, chunks: list[DemoChunk]) -> str:
    context = "\n".join(c.text for c in chunks)
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=512,
        messages=[
            {"role": "system", "content": f"Answer using ONLY this context:\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


result = traced_rag_query("What does tracing record for each request?", KeywordRetriever(), generator)
print("\nAnswer  :", result["answer"])
print("Trace ID:", result["trace_id"])
print("\nSpans:")
for s in tracer.get_trace(result["trace_id"]):
    parent = f" (parent {s.parent_id})" if s.parent_id else ""
    print(f"  {s.name:<12} {s.duration_ms:>8.2f} ms  {s.status}{parent}  {s.attributes}")
