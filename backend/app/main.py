from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.query import router as query_router
from app.core.config import get_settings
from app.services.generation import GenerationService
from app.services.retrieval import RetrievalService
from app.utils.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger = setup_logging(settings.log_level)
    cfg = settings.load_exported_rag_config()

    collection_name = settings.collection_name or cfg.get("collection_name", "nasa_rag_docs")
    embedding_model = settings.embedding_model or cfg.get("embedding_model", "all-MiniLM-L6-v2")
    ollama_model = settings.ollama_model or cfg.get("ollama_model", "qwen2.5:1.5b")
    top_k = settings.top_k if settings.top_k is not None else int(cfg.get("top_k", 5))
    min_sim = settings.min_similarity if settings.min_similarity is not None else float(cfg.get("min_similarity", 0.30))

    logger.info("Starting %s...", settings.app_name)
    app.state.documents = list(cfg.get("documents", []))
    app.state.retrieval_service = RetrievalService(
        vector_store_path=settings.resolved_vector_store_path,
        collection_name=collection_name,
        embedding_model_name=embedding_model,
        default_top_k=top_k,
        default_min_similarity=min_sim,
    )
    app.state.generation_service = GenerationService(
        ollama_base_url=settings.ollama_base_url,
        model_name=ollama_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    logger.info("Ready to serve /health and /query.")
    yield


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="RAG API serving grounded, cited answers over official NASA PDFs.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query_router)
