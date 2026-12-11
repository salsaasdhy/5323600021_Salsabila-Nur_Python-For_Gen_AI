# tests/test_chat.py
# Jalankan dari folder ai_backend:  pytest tests/ -v
import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

from src.main import app


@pytest.fixture(scope="module")
def client():
    # "with" supaya lifespan (startup: app.state.openai, start_time) ikut dijalankan
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth(client):
    response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code in (401, 403)  # missing X-API-Key header (403 di FastAPI lama, 401 di versi baru)


def test_chat_invalid_model(client):
    response = client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
    )
    assert response.status_code == 422  # pydantic validation error
