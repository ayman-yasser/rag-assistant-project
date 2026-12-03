import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


class APIClientError(Exception):
    """Raised when the FastAPI backend is unreachable or returns an error."""


def get_api_base_url() -> str:
    """Read API_BASE_URL strictly from environment variables (never hard-coded)."""
    url = os.getenv("API_BASE_URL", "").strip().rstrip("/")
    if not url:
        raise APIClientError(
            "API_BASE_URL is not set. Copy frontend/.env.example to frontend/.env and set API_BASE_URL."
        )
    return url


def get_request_timeout() -> int:
    try:
        return max(10, int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120")))
    except ValueError:
        return 120


def check_backend_health() -> dict[str, Any]:
    """Call GET /health on the FastAPI backend."""
    base_url = get_api_base_url()
    try:
        resp = requests.get(f"{base_url}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        raise APIClientError(f"Could not reach backend at {base_url}: {exc}") from exc


def ask_question(question: str) -> dict[str, Any]:
    """Send a question to POST /query and return {'answer': str, 'sources': list[str]}."""
    base_url = get_api_base_url()
    timeout = get_request_timeout()
    try:
        resp = requests.post(f"{base_url}/query", json={"question": question}, timeout=timeout)
    except requests.Timeout as exc:
        raise APIClientError(f"Request timed out after {timeout}s waiting for the local LLM.") from exc
    except requests.RequestException as exc:
        raise APIClientError(f"Cannot reach backend at {base_url}. Make sure FastAPI is running.") from exc

    if resp.status_code == 422:
        raise APIClientError("Please enter a valid question (at least 3 characters).")
    if not resp.ok:
        detail = resp.json().get("detail", resp.text[:200]) if resp.headers.get("content-type", "").startswith("application/json") else resp.text[:200]
        raise APIClientError(f"Backend error (HTTP {resp.status_code}): {detail}")

    data = resp.json()
    return {"answer": data.get("answer", ""), "sources": data.get("sources", [])}
