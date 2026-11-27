import json
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from backend/.env and environment variables."""

    app_name: str = "NASA RAG Document Assistant API"
    app_version: str = "1.0.0"

    vector_store_dir: str = "data/vector_store"
    collection_name: str = "nasa_rag_docs"
    embedding_model: str = "all-MiniLM-L6-v2"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"

    top_k: int = 5
    min_similarity: float = 0.30
    llm_temperature: float = 0.1
    llm_max_tokens: int = 300

    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501,http://localhost:7860,http://127.0.0.1:7860"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_vector_store_path(self) -> Path:
        path = Path(self.vector_store_dir)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        return path

    def get_cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def load_exported_rag_config(self) -> dict:
        cfg_path = self.resolved_vector_store_path / "rag_config.json"
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        return {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
