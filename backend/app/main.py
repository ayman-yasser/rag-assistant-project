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
    exported_cfg = settings.load_exported_rag_config()

    collection_name = settings.collection_name or exported_cfg.get("collection_name", "nasa_rag_docs")
    embedding_model = settings.embedding_model or exported_cfg.get("embedding_model", "all-MiniLM-L6-v2")

    logger.info("Starting %s v%s...", settings.app_name, settings.app_version)
    app.state.retrieval_service = RetrievalService(
        vector_store_path=settings.resolved_vector_store_path,
        collection_name=collection_name,
        embedding_model_name=embedding_model,
        default_top_k=settings.top_k,
        default_min_similarity=settings.min_similarity,
    )
    app.state.generation_service = GenerationService(
        ollama_base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    logger.info("Startup complete. Ready to serve /health and /query.")
    yield
    logger.info("Shutting down %s.", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="RAG API serving grounded, cited answers over official public-domain NASA PDFs.",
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
    return app


app = create_app()
