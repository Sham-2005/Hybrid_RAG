"""Public request and response schemas for local grounded chat."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.search import RetrievedChunkOut


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[str] = None
    document_ids: Optional[List[int]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    max_tokens: Optional[int] = Field(default=None, ge=64, le=8192)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class ChatSource(BaseModel):
    source_index: int
    chunk_id: str
    document_id: int
    document_name: str
    page_number: Optional[int] = None


class RerankingScore(BaseModel):
    chunk_id: str
    score: float = Field(description="Raw cross-encoder relevance score, not a probability.")
    original_rank: Optional[int] = None
    new_rank: Optional[int] = None


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: List[ChatSource]
    retrieved_chunks: List[RetrievedChunkOut]
    reranking_scores: List[RerankingScore]
    processing_time: Dict[str, int]
    model_name: str
    grounded: bool


class OllamaHealthResponse(BaseModel):
    reachable: bool
    base_url: str
    configured_model: str
    model_available: bool
    installed_models: List[str]
    error: Optional[str] = None
