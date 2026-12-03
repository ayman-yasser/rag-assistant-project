import logging
import time

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.query import HealthResponse, QueryRequest, QueryResponse

logger = logging.getLogger("rag_backend.routes")
router = APIRouter(tags=["RAG Assistant"])


@router.get("/")
def root(request: Request) -> dict[str, str]:
    return {"service": request.app.title, "docs": "/docs", "health": "/health", "query": "/query"}


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    retrieval = request.app.state.retrieval_service
    generation = request.app.state.generation_service
    connected, model_ready = generation.check_connection_and_model()
    return HealthResponse(
        status="ok",
        vector_store_chunks=retrieval.chunk_count(),
        embedding_model=retrieval.embedding_model_name,
        ollama_model=generation.model_name,
        ollama_connected=connected,
        ollama_model_ready=model_ready,
        documents=list(getattr(request.app.state, "documents", [])),
    )


@router.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest, request: Request) -> QueryResponse:
    t0 = time.time()
    chunks = request.app.state.retrieval_service.retrieve(payload.question)
    try:
        answer, sources = request.app.state.generation_service.generate_answer(payload.question, chunks)
    except Exception as exc:
        logger.exception("Ollama generation failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Local Ollama LLM request failed: {exc}",
        ) from exc

    logger.info("Answered in %.2fs | chunks=%d | q='%s'", time.time() - t0, len(chunks), payload.question[:80])
    return QueryResponse(answer=answer, sources=sources)
