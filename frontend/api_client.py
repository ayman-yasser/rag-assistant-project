import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

# Load frontend/.env automatically if present
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


class APIClientError(Exception):
    """Raised when the RAG backend API cannot be reached or returns an error."""


def get_api_base_url() -> str:
    """Read API_BASE_URL strictly from environment variables (never hard-coded)."""
    base_url = os.getenv("API_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        raise APIClientError(
            "API_BASE_URL environment variable is not set. "
            "Copy frontend/.env.example to frontend/.env and configure API_BASE_URL."
        )
    return base_url


def get_request_timeout() -> int:
    raw = os.getenv("REQUEST_TIMEOUT_SECONDS", "120").strip()
    try:
        return max(10, int(raw))
    except ValueError:
        return 120


def check_backend_health() -> dict[str, Any]:
    """Call GET /health on the FastAPI backend."""
    base_url = get_api_base_url()
    try:
        resp = requests.get(f"{base_url}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError as exc:
        raise APIClientError(
            f"Could not connect to the backend API at {base_url}. "
            "Make sure FastAPI (uvicorn) is running."
        ) from exc
    except requests.Timeout as exc:
        raise APIClientError("Health check timed out while contacting the backend API.") from exc
    except requests.HTTPError as exc:
        raise APIClientError(f"Backend health check returned HTTP {resp.status_code}.") from exc
    except ValueError as exc:
        raise APIClientError("Backend health check returned invalid JSON.") from exc


def ask_question(question: str) -> dict[str, Any]:
    """Send a question to POST /query and return {'answer': str, 'sources': list[str]}."""
    base_url = get_api_base_url()
    timeout = get_request_timeout()
    try:
        resp = requests.post(
            f"{base_url}/query",
            json={"question": question},
            timeout=timeout,
        )
    except requests.ConnectionError as exc:
        raise APIClientError(
            f"Cannot reach the backend API at {base_url}. "
            "Please verify the FastAPI server is running and try again."
        ) from exc
    except requests.Timeout as exc:
        raise APIClientError(
            f"The request timed out after {timeout}s while waiting for the local LLM. "
            "Please try again or ask a shorter question."
        ) from exc
    except requests.RequestException as exc:
        raise APIClientError(f"Unexpected network error: {exc}") from exc

    if resp.status_code == 422:
        raise APIClientError("Please enter a valid question (at least 3 characters).")
    if resp.status_code == 503:
        detail = _extract_error_detail(resp)
        raise APIClientError(
            f"The local Ollama LLM service is unavailable. {detail}".strip()
        )
    if not resp.ok:
        detail = _extract_error_detail(resp)
        raise APIClientError(f"Backend returned HTTP {resp.status_code}: {detail}")

    try:
        data = resp.json()
    except ValueError as exc:
        raise APIClientError("Backend returned an invalid JSON response.") from exc

    return {
        "answer": data.get("answer", ""),
        "sources": data.get("sources", []),
    }


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and "detail" in body:
            return str(body["detail"])
    except ValueError:
        pass
    return resp.text[:200]
