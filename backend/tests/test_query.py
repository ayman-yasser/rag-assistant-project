from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["docs"] == "/docs"
    assert resp.json()["health"] == "/health"


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["vector_store_chunks"] > 0
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert isinstance(body["ollama_connected"], bool)
    assert isinstance(body["ollama_model_ready"], bool)
    assert isinstance(body["documents"], list) and len(body["documents"]) >= 1


def test_query_happy_path(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    fake_chat = MagicMock(
        return_value={
            "message": {
                "content": "NASA selected Blue Origin, Dynetics, and SpaceX for HLS [artemis_plan.pdf, p. 21]."
            }
        }
    )
    monkeypatch.setattr(app.state.generation_service.client, "chat", fake_chat)

    resp = client.post(
        "/query",
        json={"question": "Which three U.S. companies did NASA select for the Artemis Human Landing System (HLS)?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Blue Origin" in body["answer"]
    assert any("artemis_plan.pdf" in s for s in body["sources"])
    fake_chat.assert_called_once()


def test_query_lowercase_acronym_retrieves_melfi(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    fake_chat = MagicMock(
        return_value={"message": {"content": "MELFI is a freezer for ISS samples [iss_reference_guide_2015.pdf, p. 10]."}}
    )
    monkeypatch.setattr(app.state.generation_service.client, "chat", fake_chat)

    resp = client.post("/query", json={"question": "what is melfi on the iss?"})
    assert resp.status_code == 200
    assert any("iss_reference_guide_2015.pdf" in s for s in resp.json()["sources"])


def test_query_out_of_scope_returns_refusal_without_sources(client: TestClient):
    resp = client.post("/query", json={"question": "What was the final score of the 2022 FIFA World Cup final?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "could not find enough information" in body["answer"].lower()
    assert body["sources"] == []


def test_query_ollama_unavailable_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def fail_chat(*args, **kwargs):
        raise ConnectionError("Ollama unreachable")

    monkeypatch.setattr(app.state.generation_service.client, "chat", fail_chat)
    resp = client.post("/query", json={"question": "What launch vehicle will launch JWST and what orbit will it use?"})
    assert resp.status_code == 503
    assert "Ollama" in resp.json()["detail"]


@pytest.mark.parametrize(
    "invalid_payload",
    [{}, {"question": ""}, {"question": "   "}, {"question": "hi"}, {"wrong_field": "What is Artemis?"}],
)
def test_query_invalid_input_returns_422(client: TestClient, invalid_payload: dict):
    resp = client.post("/query", json=invalid_payload)
    assert resp.status_code == 422
