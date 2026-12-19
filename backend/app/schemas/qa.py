"""Schemas for RAG question answering and chat sessions."""

from typing import List, Optional
from pydantic import BaseModel, Field

from app.schemas.search import RetrievedChunkOut


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_uuid: Optional[str] = None
    document_ids: Optional[List[int]] = None
    top_n: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    max_tokens: Optional[int] = Field(default=None, ge=64, le=8192)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class AskResponse(BaseModel):
    session_uuid: str
    query: str
    answer: str
    model_name: str
    citations: List[RetrievedChunkOut]
    timings_ms: dict
    grounded: bool


class ChatMessageOut(BaseModel):
    id: int
    role: str
    content: str
    citations: List[dict]
    model_name: Optional[str] = None
    latency_ms: Optional[int] = None
    created_at: str


class ChatSessionOut(BaseModel):
    id: int
    uuid: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ChatSessionDetailResponse(BaseModel):
    session: ChatSessionOut
    messages: List[ChatMessageOut]
