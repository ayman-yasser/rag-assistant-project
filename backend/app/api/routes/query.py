import logging
import time

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.query import HealthResponse, QueryRequest, QueryResponse

logger = logging.getLogger("rag_backend.routes")
router = APIRouter(tags=["RAG Assistant"])


@router.get("/health", response_model=HealthResponse, summary="Check API, vector store, and Ollama health")
def health_check(request: Request) -> HealthResponse:
    retrieval = request.app.state.retrieval_service
    generation = request.app.state.generation_service
    return HealthResponse(
        status="ok",
        vector_store_chunks=retrieval.chunk_count(),
        embedding_model=retrieval.embedding_model_name,
        ollama_model=generation.model_name,
        ollama_connected=generation.check_connection(),
    )


@router.post("/query", response_model=QueryResponse, summary="Ask a question grounded in NASA documents")
def query_documents(payload: QueryRequest, request: Request) -> QueryResponse:
    t0 = time.time()
    retrieval = request.app.state.retrieval_service
    generation = request.app.state.generation_service

    chunks = retrieval.retrieve(payload.question)
    try:
        answer, sources = generation.generate_answer(payload.question, chunks)
    except Exception as exc:
        logger.exception("LLM generation failed for question '%s'", payload.question[:80])
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Local Ollama LLM request failed: {exc}",
        ) from exc

    elapsed = round(time.time() - t0, 2)
    logger.info(
        "Answered query in %.2fs | chunks=%d | sources=%d | q='%s'",
        elapsed,
        len(chunks),
        len(sources),
        payload.question[:80],
    )
    return QueryResponse(answer=answer, sources=sources)
