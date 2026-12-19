"""Schemas for Phase 1 extraction and Phase 2 chunking + embedding persistence."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class IngestionJobOut(BaseModel):
    id: int
    document_id: int
    status: str
    progress_pct: int
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error_detail: Optional[str] = None


class DocumentOut(BaseModel):
    id: int
    uuid: str
    filename: str
    file_type: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    status: str
    page_count: Optional[int] = None
    word_count: int = 0
    character_count: int = 0
    segment_count: int = 0
    chunk_count: int = 0
    embedded_chunk_count: int = 0
    embedding_status: str = "pending"
    metadata: Dict[str, Any] = {}
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    latest_job: Optional[IngestionJobOut] = None


class DocumentUploadResponse(BaseModel):
    document: DocumentOut
    job: IngestionJobOut


class DocumentListResponse(BaseModel):
    items: List[DocumentOut]
    total: int
    limit: int
    offset: int


class ExtractedSegmentOut(BaseModel):
    id: int
    document_id: int
    segment_index: int
    content: str
    word_count: int
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    metadata: Dict[str, Any]
    filename: Optional[str] = None


class DocumentContentResponse(BaseModel):
    document: DocumentOut
    segments: List[ExtractedSegmentOut]
    total_segments: int
    full_text: str


class ChunkOut(BaseModel):
    id: int
    chunk_id: str
    document_id: int
    document_name: str
    chunk_index: int
    chunk_content: str
    token_count: int
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    content_hash: str
    embedding_status: str
    embedding_model: Optional[str] = None
    embedding_dim: Optional[int] = None
    is_normalized: bool = True
    embedding_error: Optional[str] = None
    embedding_norm: Optional[float] = None
    embedding_preview: Optional[List[float]] = None
    metadata: Dict[str, Any] = {}


class ChunkListResponse(BaseModel):
    items: List[ChunkOut]
    total: int
    limit: int
    offset: int


class ReprocessRequest(BaseModel):
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)
    force_reembed: bool = False

    @model_validator(mode="after")
    def check_overlap(self):
        if self.chunk_size is not None and self.chunk_overlap is not None:
            if self.chunk_overlap >= self.chunk_size:
                raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ReprocessResponse(BaseModel):
    document_id: int
    chunk_count: int
    newly_embedded: int
    reused_from_cache: int
    embedding_dim: int
    embedding_model: str
