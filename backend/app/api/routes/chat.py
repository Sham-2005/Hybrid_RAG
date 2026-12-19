"""Local Ollama grounded chat and model availability endpoints."""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import AppContainer, get_container
from app.core.exceptions import ValidationError
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    OllamaHealthResponse,
    RerankingScore,
    ChatSource,
)
from app.schemas.search import RetrievedChunkOut

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.get("/health", response_model=OllamaHealthResponse)
async def ollama_health(
    container: AppContainer = Depends(get_container),
) -> OllamaHealthResponse:
    """Check local Ollama connectivity and configured model installation."""
    return OllamaHealthResponse(**await container.ollama_client.check_health())


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Answer a question from hybrid-retrieved and cross-encoder-ranked document chunks."""
    if not payload.question.strip():
        raise ValidationError("question must contain non-whitespace text.")
    result = await container.rag_service.ask(
        query=payload.question.strip(),
        session_uuid=payload.conversation_id,
        document_ids=payload.document_ids,
        top_n=payload.top_k,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
    )
    citations = result["citations"]
    return ChatResponse(
        conversation_id=result["session_uuid"],
        answer=result["answer"],
        sources=[
            ChatSource(
                source_index=index,
                chunk_id=citation["chunk_id"],
                document_id=citation["document_id"],
                document_name=citation.get("document_name") or citation["filename"],
                page_number=citation.get("page_number"),
            )
            for index, citation in enumerate(citations, start=1)
        ],
        retrieved_chunks=[RetrievedChunkOut(**citation) for citation in citations],
        reranking_scores=[
            RerankingScore(
                chunk_id=citation["chunk_id"],
                score=citation["rerank_score"] or 0.0,
                original_rank=citation.get("original_rank"),
                new_rank=citation.get("final_rank"),
            )
            for citation in citations
        ],
        processing_time={
            "retrieval_ms": result["timings_ms"]["retrieval_ms"],
            "reranking_ms": result["timings_ms"]["rerank_ms"],
            "generation_ms": result["timings_ms"]["generation_ms"],
            "total_ms": result["timings_ms"]["total_ms"],
        },
        model_name=result["model_name"],
        grounded=result["grounded"],
    )


@router.post("/stream")
async def stream_chat(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    """Stream evidence, answer tokens, and completion timings as server-sent events."""
    if not payload.question.strip():
        raise ValidationError("question must contain non-whitespace text.")
    await container.ollama_client.ensure_ready()
    events = container.rag_service.stream_ask(
        query=payload.question.strip(),
        session_uuid=payload.conversation_id,
        document_ids=payload.document_ids,
        top_n=payload.top_k,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
        readiness_checked=True,
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
