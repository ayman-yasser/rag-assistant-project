import json
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings loaded from backend/.env (falls back to rag_config.json)."""

    app_name: str = "NASA RAG Document Assistant API"
    app_version: str = "1.0.0"

    vector_store_dir: str = "data/vector_store"
    collection_name: str | None = None
    embedding_model: str | None = None

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str | None = None

    top_k: int | None = None
    min_similarity: float | None = None
    llm_temperature: float = 0.1
    llm_max_tokens: int = 300

    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_vector_store_path(self) -> Path:
        path = Path(self.vector_store_dir)
        return path if path.is_absolute() else (BACKEND_ROOT / path).resolve()

    def get_cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def load_exported_rag_config(self) -> dict:
        cfg_path = self.resolved_vector_store_path / "rag_config.json"
        return json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
