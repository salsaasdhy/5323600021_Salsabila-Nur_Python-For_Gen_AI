# src/routers/health.py
from fastapi import APIRouter, Request
from pydantic import BaseModel
import time, os, asyncio

router = APIRouter()


class HealthResponse(BaseModel):
    status:   str
    uptime_s: float
    version:  str
    checks:   dict


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)

    # Run dependency checks
    checks: dict = {}

    # Check OpenRouter reachability (embedding 1 kata: murah & cepat)
    try:
        await req.app.state.openai.embeddings.create(model="openai/text-embedding-3-small", input=["ping"])
        checks["openrouter"] = "ok"
    except Exception as e:
        checks["openrouter"] = f"error: {e}"

    return HealthResponse(
        status   = "ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s = uptime,
        version  = os.environ.get("APP_VERSION", "1.0.0"),
        checks   = checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic Prometheus-compatible metrics endpoint.
    For production use the prometheus-fastapi-instrumentator library.
    """
    return {
        "uptime_seconds":   round(time.time() - req.app.state.start_time, 1),
        "requests_total":   getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total":     getattr(req.app.state, "tokens_total", 0),
    }
