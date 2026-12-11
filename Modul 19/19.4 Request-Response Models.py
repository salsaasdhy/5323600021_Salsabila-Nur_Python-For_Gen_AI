# ============================================================
# Module 19 - FastAPI for GenAI Backends
# 19.4 Request/Response Models
# ============================================================

# src/models/requests.py
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages:      list[Message] = Field(..., min_length=1, max_length=100)
    model:         str           = Field(default="openai/gpt-4o-mini")
    temperature:   float         = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens:    int           = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream:        bool          = False
    session_id:    Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {
            "openai/gpt-4o-mini", "openai/gpt-4o",
        }
        if v not in allowed:
            raise ValueError(f"Model must be one of {allowed}")
        return v


class RAGRequest(BaseModel):
    query:           str            = Field(..., min_length=1, max_length=5000)
    collection_name: str            = Field(default="default")
    k:               int            = Field(default=5, ge=1, le=20)
    use_reranking:   bool           = False
    metadata_filter: Optional[dict] = None
    model:           str            = Field(default="openai/gpt-4o-mini")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str       = Field(default="openai/text-embedding-3-small")




# src/models/responses.py
class ChatResponse(BaseModel):
    response:      str
    session_id:    Optional[str]
    model:         str
    input_tokens:  int
    output_tokens: int
    latency_ms:    float


class RAGResponse(BaseModel):
    answer:      str
    sources:     list[dict]
    chunks_used: int
    latency_ms:  float


class HealthResponse(BaseModel):
    status:   str
    uptime_s: float
    version:  str


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
from pydantic import ValidationError

samples = [
    ("ChatRequest valid", ChatRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
    ("ChatRequest model salah", ChatRequest, {"messages": [{"role": "user", "content": "Hi"}], "model": "gpt-9000"}),
    ("ChatRequest temperature > 2", ChatRequest, {"messages": [{"role": "user", "content": "Hi"}], "temperature": 3}),
    ("RAGRequest valid", RAGRequest, {"query": "What is RAG?", "k": 3}),
    ("RAGRequest k terlalu besar", RAGRequest, {"query": "What is RAG?", "k": 50}),
    ("EmbedRequest list kosong", EmbedRequest, {"texts": []}),
]
for name, model_cls, payload in samples:
    try:
        obj = model_cls(**payload)
        print(f"[VALID]   {name}: {obj.model_dump()}")
    except ValidationError as e:
        print(f"[INVALID] {name}: {e.errors()[0]['msg']}")

print()
print(ChatResponse(response="Hello!", session_id=None, model="openai/gpt-4o-mini",
                   input_tokens=5, output_tokens=3, latency_ms=120.5))
