"""Semantic vector search routes."""

from fastapi import APIRouter, Depends

from app.api.deps import AppContainer, get_container
from app.core.exceptions import ValidationError
from app.schemas.search import (
    HybridSearchRequest,
    HybridSearchResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
    RerankRequest,
    RerankResponse,
)
import time

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/rerank", response_model=RerankResponse)
async def rerank_search(
    payload: RerankRequest,
    container: AppContainer = Depends(get_container),
) -> RerankResponse:
    """Run hybrid candidate retrieval followed by local BGE relevance scoring."""
    if not payload.query.strip():
        raise ValidationError("query must contain non-whitespace text.")
    if payload.candidate_count > container.settings.reranker_candidate_limit:
        raise ValidationError(
            f"candidate_count cannot exceed {container.settings.reranker_candidate_limit}."
        )

    started = time.perf_counter()
    hybrid = await container.hybrid_retriever.retrieve(
        payload.query.strip(),
        document_ids=payload.document_ids,
        vector_k=payload.candidate_count,
        bm25_k=payload.candidate_count,
        rrf_k=container.settings.rrf_k,
        rrf_top_k=payload.candidate_count,
    )
    original, selected, rerank_ms = await container.reranker.rerank_with_details(
        payload.query.strip(), hybrid.rrf_hits, top_n=payload.top_k
    )

    def output_hit(hit):
        data = hit.to_dict()
        data["new_rank"] = hit.final_rank
        return data

    return RerankResponse(
        query=payload.query,
        original_hybrid_results=[output_hit(hit) for hit in original],
        reranked_results=[output_hit(hit) for hit in selected],
        candidate_count=len(original),
        top_k=min(payload.top_k, len(selected)),
        retrieval_ms=hybrid.retrieval_ms,
        rerank_ms=rerank_ms,
        total_ms=int((time.perf_counter() - started) * 1000),
    )


@router.post("/hybrid", response_model=HybridSearchResponse)
async def hybrid_search(
    payload: HybridSearchRequest,
    container: AppContainer = Depends(get_container),
) -> HybridSearchResponse:
    """Compare independent BM25 and FAISS lists with an RRF combined ranking."""
    if not payload.query.strip():
        raise ValidationError("query must contain non-whitespace text.")
    output = await container.hybrid_retriever.retrieve(
        payload.query.strip(),
        document_ids=payload.document_ids,
        vector_k=payload.vector_k or container.settings.vector_top_k,
        bm25_k=payload.bm25_k or container.settings.bm25_top_k,
        rrf_k=payload.rrf_k,
        rrf_top_k=payload.top_k,
    )
    return HybridSearchResponse(
        query=payload.query,
        bm25_results=[hit.to_dict() for hit in output.bm25_hits],
        faiss_results=[hit.to_dict() for hit in output.vector_hits],
        combined_results=[hit.to_dict() for hit in output.rrf_hits],
        vector_candidates=len(output.vector_hits),
        bm25_candidates=len(output.bm25_hits),
        retrieval_ms=output.retrieval_ms,
    )


@router.post("/semantic", response_model=SemanticSearchResponse)
async def semantic_search(
    payload: SemanticSearchRequest,
    container: AppContainer = Depends(get_container),
) -> SemanticSearchResponse:
    """Retrieve content by local all-MiniLM-L6-v2 cosine similarity."""
    if not payload.query.strip():
        raise ValidationError("query must contain non-whitespace text.")
    result = await container.semantic_retriever.search(
        payload.query.strip(), top_k=payload.top_k, document_ids=payload.document_ids
    )
    return SemanticSearchResponse(
        query=payload.query,
        results=result["results"],
        total=len(result["results"]),
        search_ms=result["search_ms"],
    )
