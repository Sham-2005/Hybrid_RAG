"""Document upload, Phase 1 content viewing, Phase 2 chunk/embedding inspection, reprocessing, and deletion."""

from pathlib import Path
from typing import Optional
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile, status
import numpy as np
import pymupdf

from app.api.deps import AppContainer, get_container
from app.core.exceptions import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    UnsupportedFileError,
    ValidationError,
)
from app.core.security import (
    detect_file_type,
    sanitize_filename,
    validate_file_content,
    validate_mime_type,
)
from app.db.models import ChunkRecord, DocumentRecord, IngestionJobRecord
from app.ml.embedding_service import bytes_to_vector
from app.schemas.document import (
    ChunkListResponse,
    ChunkOut,
    DocumentContentResponse,
    DocumentListResponse,
    DocumentOut,
    DocumentUploadResponse,
    ExtractedSegmentOut,
    IngestionJobOut,
    ReprocessRequest,
    ReprocessResponse,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


def _to_job_out(job: Optional[IngestionJobRecord]) -> Optional[IngestionJobOut]:
    if not job:
        return None
    return IngestionJobOut(
        id=job.id,
        document_id=job.document_id,
        status=job.status,
        progress_pct=job.progress_pct,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_detail=("Document processing failed. Check backend logs for details." if job.status == "failed" else None),
    )


def _to_doc_out(doc: DocumentRecord, job: Optional[IngestionJobRecord] = None) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        uuid=doc.uuid,
        filename=doc.filename,
        file_type=doc.file_type,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        sha256_hash=doc.sha256_hash,
        status=doc.status,
        page_count=doc.page_count,
        word_count=doc.word_count,
        character_count=doc.character_count,
        segment_count=doc.segment_count,
        chunk_count=doc.chunk_count,
        embedded_chunk_count=doc.embedded_chunk_count,
        embedding_status=doc.embedding_status,
        metadata=doc.metadata,
        error_message=("Document processing failed. Check backend logs for details." if doc.status == "failed" else None),
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        latest_job=_to_job_out(job),
    )


def _to_chunk_out(chunk: ChunkRecord, *, include_embedding_preview: bool) -> ChunkOut:
    emb_norm: Optional[float] = None
    emb_preview: Optional[List[float]] = None
    if include_embedding_preview and chunk.embedding_blob and chunk.embedding_dim:
        vec = bytes_to_vector(chunk.embedding_blob, chunk.embedding_dim)
        emb_norm = round(float(np.linalg.norm(vec)), 6)
        emb_preview = [round(float(x), 6) for x in vec[:8].tolist()]

    return ChunkOut(
        id=chunk.id,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_name=chunk.document_name,
        chunk_index=chunk.chunk_index,
        chunk_content=chunk.content,
        token_count=chunk.token_count,
        page_number=chunk.page_number,
        section_label=chunk.section_label,
        content_hash=chunk.content_hash,
        embedding_status=chunk.embedding_status,
        embedding_model=chunk.embedding_model,
        embedding_dim=chunk.embedding_dim,
        is_normalized=chunk.is_normalized,
        embedding_error=("Embedding generation failed. Check backend logs for details." if chunk.embedding_status == "failed" else None),
        embedding_norm=emb_norm,
        embedding_preview=emb_preview,
        metadata=chunk.metadata,
    )


def _precheck_corrupted_stream(file_bytes: bytes, file_type: str) -> None:
    """Verify binary container integrity before persisting the uploaded document."""
    if file_type == "pdf":
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                if len(doc) == 0:
                    raise UnsupportedFileError("Corrupted or empty PDF: zero pages found.")
        except UnsupportedFileError:
            raise
        except Exception as exc:
            raise UnsupportedFileError(f"Corrupted PDF document: {exc}") from exc


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    container: AppContainer = Depends(get_container),
) -> DocumentUploadResponse:
    """Validate file and enqueue Phase 1 extraction + Phase 2 chunking & embedding."""
    safe_name = sanitize_filename(file.filename or "")
    file_type = detect_file_type(safe_name)
    mime_type = validate_mime_type(file.content_type, file_type)
    file_bytes = await file.read(container.settings.max_upload_size_bytes + 1)
    sha256_hash = validate_file_content(
        file_bytes, file_type, container.settings.max_upload_size_bytes
    )
    _precheck_corrupted_stream(file_bytes, file_type)

    existing = container.doc_repo.get_by_hash(sha256_hash)
    if existing:
        raise DuplicateDocumentError(
            f"Document '{existing.filename}' with identical content is already uploaded (id={existing.id})."
        )

    storage_name = f"{uuid.uuid4()}.{file_type}"
    stored_path: Path = container.settings.uploads_dir / storage_name
    stored_path.write_bytes(file_bytes)

    doc, job = container.doc_repo.create_document_with_job(
        filename=safe_name,
        stored_path=str(stored_path),
        file_type=file_type,
        mime_type=mime_type,
        file_size_bytes=len(file_bytes),
        sha256_hash=sha256_hash,
    )

    background_tasks.add_task(container.ingestion_pipeline.process_document, doc.id, job.id)
    return DocumentUploadResponse(
        document=_to_doc_out(doc, job),
        job=_to_job_out(job),
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: AppContainer = Depends(get_container),
) -> DocumentListResponse:
    """List uploaded documents with metadata, chunk counts, and embedding status."""
    docs, total = container.doc_repo.list_documents(
        status=status_filter, limit=limit, offset=offset
    )
    items = [
        _to_doc_out(doc, container.doc_repo.get_latest_job(doc.id))
        for doc in docs
    ]
    return DocumentListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/{doc_id}", response_model=DocumentOut)
async def get_document(
    doc_id: int,
    container: AppContainer = Depends(get_container),
) -> DocumentOut:
    """View metadata, chunk counts, and embedding status for a single document."""
    doc = container.doc_repo.get_by_id(doc_id)
    if not doc:
        raise DocumentNotFoundError(f"Document {doc_id} not found.")
    job = container.doc_repo.get_latest_job(doc_id)
    return _to_doc_out(doc, job)


@router.get("/{doc_id}/content", response_model=DocumentContentResponse)
async def get_document_content(
    doc_id: int,
    container: AppContainer = Depends(get_container),
) -> DocumentContentResponse:
    """View Phase 1 extracted segments, page numbers, headings, and full cleaned text."""
    doc = container.doc_repo.get_by_id(doc_id)
    if not doc:
        raise DocumentNotFoundError(f"Document {doc_id} not found.")
    job = container.doc_repo.get_latest_job(doc_id)
    segments = container.doc_repo.get_document_segments(doc_id)
    full_text = "\n\n".join(seg.content for seg in segments)
    return DocumentContentResponse(
        document=_to_doc_out(doc, job),
        segments=[
            ExtractedSegmentOut(
                id=s.id,
                document_id=s.document_id,
                segment_index=s.segment_index,
                content=s.content,
                word_count=s.word_count,
                page_number=s.page_number,
                section_label=s.section_label,
                metadata=s.metadata,
                filename=s.filename,
            )
            for s in segments
        ],
        total_segments=len(segments),
        full_text=full_text,
    )


@router.get("/{doc_id}/chunks", response_model=ChunkListResponse)
async def get_document_chunks(
    doc_id: int,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    include_embedding_preview: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
) -> ChunkListResponse:
    """Inspect Phase 2 chunks, required metadata, and persisted embedding status/vectors."""
    doc = container.doc_repo.get_by_id(doc_id)
    if not doc:
        raise DocumentNotFoundError(f"Document {doc_id} not found.")
    chunks, total = container.doc_repo.list_document_chunks(doc_id, limit=limit, offset=offset)
    return ChunkListResponse(
        items=[
            _to_chunk_out(c, include_embedding_preview=include_embedding_preview)
            for c in chunks
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/{doc_id}/reprocess", response_model=ReprocessResponse)
async def reprocess_document(
    doc_id: int,
    payload: ReprocessRequest = ReprocessRequest(),
    container: AppContainer = Depends(get_container),
) -> ReprocessResponse:
    """Re-chunk Phase 1 extracted text and update persisted embeddings (reusing unchanged chunks)."""
    eff_size = payload.chunk_size or container.settings.chunk_size
    eff_overlap = (
        container.settings.chunk_overlap
        if payload.chunk_overlap is None
        else payload.chunk_overlap
    )
    if eff_overlap >= eff_size:
        raise ValidationError("chunk_overlap must be smaller than chunk_size.")

    result = await container.ingestion_pipeline.reprocess_document(
        doc_id,
        chunk_size=eff_size,
        chunk_overlap=eff_overlap,
        force_reembed=payload.force_reembed,
    )
    return ReprocessResponse(**result)


@router.delete("/{doc_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    doc_id: int,
    container: AppContainer = Depends(get_container),
) -> dict:
    """Delete a document, its segments, chunks, embeddings, and stored file."""
    deleted = await container.ingestion_pipeline.delete_document(doc_id)
    if not deleted:
        raise DocumentNotFoundError(f"Document {doc_id} not found.")
    return {"deleted": True, "document_id": doc_id}
