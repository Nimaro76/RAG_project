"""API tests.

The pipeline is injected into the app's state directly instead of loading an
index from disk, so these run in CI with no corpus and no API key.
"""

import pytest
from fastapi.testclient import TestClient

from app.api import app, state
from app.config import get_settings
from app.pipeline import RagPipeline


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    settings.embedding_backend = "hash"
    settings.generation_backend = "echo"
    settings.chunk_size = 80
    settings.chunk_overlap = 20

    with TestClient(app) as test_client:
        state["pipeline"] = RagPipeline.build_from_directory(
            "tests/fixtures/mini_corpus", settings=settings, verbose=False
        )
        state["error"] = None
        yield test_client


def test_health_reports_a_loaded_index(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True
    assert body["n_chunks"] > 0


def test_search_returns_ranked_hits(client):
    body = client.post("/search", json={"query": "durability", "top_k": 3}).json()
    assert len(body["hits"]) <= 3
    assert body["hits"][0]["score"] >= body["hits"][-1]["score"]
    assert body["hits"][0]["source"]


def test_ask_returns_answer_and_citations(client):
    body = client.post("/ask", json={"question": "what is volatile durability?"}).json()
    assert body["answer"]
    assert body["citations"]
    assert body["citations"][0]["source"]
    assert body["latency_seconds"] >= 0


def test_rejects_too_short_a_question(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_rejects_out_of_range_top_k(client):
    response = client.post("/ask", json={"question": "durability?", "top_k": 999})
    assert response.status_code == 422


def test_returns_503_when_index_is_missing():
    """A missing index must be a clear 503, not a 500 stack trace."""
    with TestClient(app) as test_client:
        state["pipeline"] = None
        state["error"] = "index not built"
        response = test_client.post("/ask", json={"question": "anything at all?"})
        assert response.status_code == 503
        assert "index not built" in response.json()["detail"]
