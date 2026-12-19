"""Question-answering and chat session endpoints."""

from typing import List

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from app.api.deps import AppContainer, get_container
from app.core.exceptions import SessionNotFoundError
from app.schemas.qa import (
    AskRequest,
    AskResponse,
    ChatMessageOut,
    ChatSessionDetailResponse,
    ChatSessionOut,
)
from app.schemas.search import RetrievedChunkOut

router = APIRouter(prefix="/qa", tags=["Q&A"])


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    payload: AskRequest,
    container: AppContainer = Depends(get_container),
) -> AskResponse:
    """Answer a question using Hybrid RAG + Cross-Encoder Reranking + local Ollama Llama 3.1."""
    result = await container.rag_service.ask(
        query=payload.query,
        session_uuid=payload.session_uuid,
        document_ids=payload.document_ids,
        top_n=payload.top_n,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
    )
    return AskResponse(
        session_uuid=result["session_uuid"],
        query=result["query"],
        answer=result["answer"],
        model_name=result["model_name"],
        citations=[RetrievedChunkOut(**c) for c in result["citations"]],
        timings_ms=result["timings_ms"],
        grounded=result["grounded"],
    )


@router.post("/stream")
async def stream_question(
    payload: AskRequest,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    """Stream citations and token deltas over Server-Sent Events (SSE)."""
    await container.ollama_client.ensure_ready()
    generator = container.rag_service.stream_ask(
        query=payload.query,
        session_uuid=payload.session_uuid,
        document_ids=payload.document_ids,
        top_n=payload.top_n,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
        readiness_checked=True,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions", response_model=List[ChatSessionOut])
async def list_sessions(
    container: AppContainer = Depends(get_container),
) -> List[ChatSessionOut]:
    """List saved Q&A chat sessions."""
    rows = container.chat_repo.list_sessions()
    return [ChatSessionOut(**row) for row in rows]


@router.get("/sessions/{session_uuid}", response_model=ChatSessionDetailResponse)
async def get_session_detail(
    session_uuid: str,
    container: AppContainer = Depends(get_container),
) -> ChatSessionDetailResponse:
    """Fetch a chat session and all stored messages/citations."""
    session = container.chat_repo.get_session_by_uuid(session_uuid)
    if not session:
        raise SessionNotFoundError(f"Chat session '{session_uuid}' not found.")
    messages = container.chat_repo.get_session_messages(session["id"])
    return ChatSessionDetailResponse(
        session=ChatSessionOut(**session, message_count=len(messages)),
        messages=[
            ChatMessageOut(
                id=m["id"],
                role=m["role"],
                content=m["content"],
                citations=m["citations"],
                model_name=m["model_name"],
                latency_ms=m["latency_ms"],
                created_at=m["created_at"],
            )
            for m in messages
        ],
    )


@router.delete("/sessions/{session_uuid}", status_code=status.HTTP_200_OK)
async def delete_session(
    session_uuid: str,
    container: AppContainer = Depends(get_container),
) -> dict:
    """Delete a chat session and its message history."""
    deleted = container.chat_repo.delete_session(session_uuid)
    if not deleted:
        raise SessionNotFoundError(f"Chat session '{session_uuid}' not found.")
    return {"deleted": True, "session_uuid": session_uuid}
