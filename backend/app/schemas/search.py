"""Schemas for semantic and hybrid retrieval APIs."""

from typing import List, Optional
from pydantic import BaseModel, Field


class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=100)
    document_ids: Optional[List[int]] = None


class SemanticSearchHit(BaseModel):
    chunk_id: str
    document_id: int
    document_name: str
    page_number: Optional[int] = None
    chunk_content: str
    chunk_index: int
    similarity_score: float
    rank: int


class SemanticSearchResponse(BaseModel):
    query: str
    results: List[SemanticSearchHit]
    total: int
    search_ms: int


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=20, ge=1, le=100)
    vector_k: Optional[int] = Field(default=None, ge=1, le=200)
    bm25_k: Optional[int] = Field(default=None, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=200)
    document_ids: Optional[List[int]] = None


class HybridSearchHit(BaseModel):
    chunk_id: str
    vector_id: int
    document_id: int
    document_name: str
    filename: str
    content: str
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rrf_rank: Optional[int] = None


class HybridSearchResponse(BaseModel):
    query: str
    bm25_results: List[HybridSearchHit]
    faiss_results: List[HybridSearchHit]
    combined_results: List[HybridSearchHit]
    vector_candidates: int
    bm25_candidates: int
    retrieval_ms: int


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    candidate_count: int = Field(default=20, ge=1, le=500)
    top_k: int = Field(default=5, ge=1, le=100)
    document_ids: Optional[List[int]] = None


class RerankedSearchHit(HybridSearchHit):
    original_rank: Optional[int] = None
    new_rank: Optional[int] = None
    rerank_score: Optional[float] = Field(
        default=None,
        description="Raw cross-encoder relevance score; not a probability or percentage.",
    )


class RerankResponse(BaseModel):
    query: str
    original_hybrid_results: List[RerankedSearchHit]
    reranked_results: List[RerankedSearchHit]
    candidate_count: int
    top_k: int
    retrieval_ms: int
    rerank_ms: int
    total_ms: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[List[int]] = None
    vector_k: int = Field(default=20, ge=1, le=100)
    bm25_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_top_k: int = Field(default=15, ge=1, le=50)
    rerank_n: int = Field(default=5, ge=1, le=25)


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    vector_id: Optional[int] = None
    document_id: int
    document_name: Optional[str] = None
    filename: str
    content: str
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rrf_rank: Optional[int] = None
    rerank_score: Optional[float] = Field(
        default=None,
        description="Raw cross-encoder relevance score, not a probability.",
    )
    final_rank: Optional[int] = None
    original_rank: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    vector_hits: List[RetrievedChunkOut]
    bm25_hits: List[RetrievedChunkOut]
    rrf_hits: List[RetrievedChunkOut]
    reranked_results: List[RetrievedChunkOut]
    timings_ms: dict
