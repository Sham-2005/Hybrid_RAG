"""System health and corpus statistics routes."""

from fastapi import APIRouter, Depends

from app.api.deps import AppContainer, get_container
from app.core.security import ALLOWED_EXTENSIONS
from app.schemas.common import DocumentStatsResponse, HealthStatus

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthStatus)
async def health_check(container: AppContainer = Depends(get_container)) -> HealthStatus:
    """Verify SQLite, indexes, local models, and Ollama connectivity."""
    sqlite_status = "ok"
    try:
        with container.db.connection() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        sqlite_status = f"error: {exc}"

    ollama_status = await container.ollama_client.check_health()

    return HealthStatus(
        status="healthy" if sqlite_status == "ok" else "degraded",
        phase="Retrievo AI Hybrid RAG",
        sqlite=sqlite_status,
        supported_formats=sorted(ALLOWED_EXTENSIONS),
        max_upload_size_mb=container.settings.max_upload_size_mb,
        chunking={
            "chunk_size_tokens": container.settings.chunk_size,
            "chunk_overlap_tokens": container.settings.chunk_overlap,
        },
        embedding_model={
            "name": container.settings.embedding_model_name,
            "loaded": container.model_registry.is_embedder_loaded,
            "dimension": container.model_registry.embedding_dimension,
            "device": container.model_registry.device,
            "batch_size": container.settings.embedding_batch_size,
            "normalize": container.settings.embedding_normalize,
            "faiss_vectors": container.vector_store.total_vectors,
            "bm25_chunks": container.bm25_store.total_documents,
            "reranker": container.settings.reranker_model_name,
            "reranker_loaded": container.model_registry.is_reranker_loaded,
        },
        indexes={
            "faiss_vectors": container.vector_store.total_vectors,
            "bm25_documents": container.bm25_store.total_documents,
        },
        ollama=ollama_status,
    )


@router.get("/stats", response_model=DocumentStatsResponse)
async def document_stats(container: AppContainer = Depends(get_container)) -> DocumentStatsResponse:
    """Return SQLite document/chunk stats, index sizes, and recent query logs."""
    stats = container.chat_repo.get_stats()
    return DocumentStatsResponse(
        **stats,
        faiss_vectors=container.vector_store.total_vectors,
        bm25_documents=container.bm25_store.total_documents,
    )
