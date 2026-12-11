# src/models/responses.py
from pydantic import BaseModel
from typing import Optional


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
