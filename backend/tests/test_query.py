from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["vector_store_chunks"] > 0
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert "ollama_connected" in body


def test_query_happy_path(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Happy path: verifies real ChromaDB retrieval + prompt construction + cited response schema."""
    fake_chat = MagicMock(
        return_value={
            "message": {
                "content": (
                    "NASA selected Blue Origin, Dynetics, and SpaceX to begin development work "
                    "on the Artemis Human Landing System (HLS) [artemis_plan.pdf, p. 21]."
                )
            }
        }
    )
    monkeypatch.setattr(app.state.generation_service.client, "chat", fake_chat)

    response = client.post(
        "/query",
        json={
            "question": (
                "Which three U.S. companies did NASA select to begin development work "
                "on the Artemis Human Landing System (HLS)?"
            )
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body and "Blue Origin" in body["answer"]
    assert "sources" in body and isinstance(body["sources"], list)
    assert len(body["sources"]) >= 1
    assert any("artemis_plan.pdf" in src for src in body["sources"])
    fake_chat.assert_called_once()


def test_query_out_of_scope_returns_refusal_without_sources(client: TestClient):
    """Out-of-scope query below similarity threshold returns grounded refusal with no sources."""
    response = client.post(
        "/query",
        json={"question": "What was the final score of the 2022 FIFA World Cup final?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "could not find enough information" in body["answer"].lower()
    assert body["sources"] == []


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "hi"},
        {"wrong_field": "What is Artemis?"},
    ],
)
def test_query_invalid_input_returns_422(client: TestClient, invalid_payload: dict):
    """Invalid payloads must return HTTP 422 Unprocessable Entity."""
    response = client.post("/query", json=invalid_payload)
    assert response.status_code == 422
