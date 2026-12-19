"""Domain data structures mirroring SQLite entities."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(slots=True)
class DocumentRecord:
    id: int
    uuid: str
    filename: str
    stored_path: str
    file_type: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    status: str
    page_count: Optional[int]
    word_count: int
    character_count: int
    segment_count: int
    chunk_count: int
    embedded_chunk_count: int
    embedding_status: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class SegmentRecord:
    id: int
    document_id: int
    segment_index: int
    content: str
    word_count: int
    page_number: Optional[int]
    section_label: Optional[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    filename: Optional[str] = None
    created_at: Optional[str] = None


@dataclass(slots=True)
class ChunkRecord:
    id: int
    chunk_id: str
    document_id: int
    document_name: str
    chunk_index: int
    content: str
    token_count: int
    page_number: Optional[int]
    section_label: Optional[str]
    content_hash: str = ""
    embedding_status: str = "pending"
    embedding_model: Optional[str] = None
    embedding_dim: Optional[int] = None
    embedding_blob: Optional[bytes] = None
    is_normalized: bool = True
    embedding_error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    filename: Optional[str] = None
    file_type: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass(slots=True)
class IngestionJobRecord:
    id: int
    document_id: int
    status: str
    progress_pct: int
    started_at: Optional[str]
    completed_at: Optional[str]
    error_detail: Optional[str]
