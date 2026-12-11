# ============================================================
# Module 20 - Evaluation & Observability
# 20.2 Structured Logging
# ------------------------------------------------------------
# Jalankan: python "20.2 Structured Logging.py"
# ============================================================

# src/middleware/logging.py
import logging, json, time, sys, uuid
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


# Attach as middleware
async def log_requests(request: Request, call_next: Callable) -> Response:
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    log.info(
        "Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )

    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)

    log.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "latency_ms": elapsed,
        },
    )
    return response


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──
from fastapi import FastAPI
from fastapi.testclient import TestClient

configure_logging("INFO")

app = FastAPI()
app.middleware("http")(log_requests)


@app.get("/hello")
async def hello() -> dict:
    return {"msg": "hello"}


with TestClient(app) as client:
    client.get("/hello")
    client.get("/tidak-ada")   # 404 juga tercatat

log.warning("Contoh log dengan field tambahan", extra={"user_id": "u123", "tokens": 512})
try:
    1 / 0
except ZeroDivisionError:
    log.exception("Contoh log error dengan traceback")
