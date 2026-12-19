"""Shared error, health, and stats response schemas."""

from typing import Any, Dict, List
from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthStatus(BaseModel):
    status: str
    phase: str
    sqlite: str
    supported_formats: List[str]
    max_upload_size_mb: int
    chunking: Dict[str, Any]
    embedding_model: Dict[str, Any]
    indexes: Dict[str, Any]
    ollama: Dict[str, Any]


class DocumentStatsResponse(BaseModel):
    total_documents: int
    processed_documents: int
    failed_documents: int
    total_segments: int
    total_chunks: int
    total_embedded_chunks: int
    total_words: int
    faiss_vectors: int = 0
    bm25_documents: int = 0
    recent_queries: List[Dict[str, Any]] = []
