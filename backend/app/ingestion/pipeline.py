"""Document ingestion pipeline: extraction, token chunking, local embedding persistence, and index sync."""

import asyncio
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError, EmbeddingError, IngestionError
from app.db.models import SegmentRecord
from app.db.repositories import DocumentRepository
from app.ingestion.chunker import DocumentChunker
from app.ingestion.extractors import ExtractedSegment, extract_document
from app.ml.embedding_service import EmbeddingService, bytes_to_vector
from app.retrieval.bm25_store import BM25Store
from app.retrieval.vector_store import FaissVectorStore
import numpy as np

logger = logging.getLogger(__name__)


def _build_document_metadata(
    *,
    file_type: str,
    mime_type: str,
    segments: List[ExtractedSegment],
    chunk_size: int,
    chunk_overlap: int,
    chunk_count: int = 0,
    embedding_model: Optional[str] = None,
    embedding_dim: Optional[int] = None,
) -> tuple[Dict[str, Any], int | None, int, int]:
    """Compute document-level statistics, headings, columns, page count, and chunking config."""
    full_text = "\n\n".join(seg.text for seg in segments)
    word_count = sum(len(seg.text.split()) for seg in segments)
    character_count = len(full_text)

    page_numbers = [seg.page_number for seg in segments if seg.page_number is not None]
    total_pages_meta = [
        seg.metadata.get("total_pages")
        for seg in segments
        if isinstance(seg.metadata.get("total_pages"), int)
    ]
    page_count = (
        max(total_pages_meta)
        if total_pages_meta
        else (max(page_numbers) if page_numbers else None)
    )

    headings = []
    seen_headings = set()
    for seg in segments:
        label = seg.section_label
        if label and label not in seen_headings and not label.startswith("Page "):
            seen_headings.add(label)
            headings.append(label)

    metadata: Dict[str, Any] = {
        "file_type": file_type,
        "mime_type": mime_type,
        "segment_count": len(segments),
        "chunk_count": chunk_count,
        "chunk_size_tokens": chunk_size,
        "chunk_overlap_tokens": chunk_overlap,
        "word_count": word_count,
        "character_count": character_count,
    }
    if embedding_model:
        metadata["embedding_model"] = embedding_model
    if embedding_dim:
        metadata["embedding_dim"] = embedding_dim
    if page_count is not None:
        metadata["page_count"] = page_count
        metadata["extracted_pages"] = len(page_numbers)
    if headings:
        metadata["sections"] = headings[:50]
    if segments and "columns" in segments[0].metadata:
        metadata["columns"] = segments[0].metadata["columns"]
        metadata["total_rows"] = sum(
            int(seg.metadata.get("row_count", 0)) for seg in segments
        )

    return metadata, page_count, word_count, character_count


class IngestionPipeline:
    """Orchestrates extraction, chunking, embedding persistence, and optional FAISS/BM25 sync."""

    def __init__(
        self,
        *,
        settings: Settings,
        doc_repo: DocumentRepository,
        embedding_service: EmbeddingService,
        vector_store: Optional[FaissVectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
    ):
        self.settings = settings
        self.doc_repo = doc_repo
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self._index_lock = threading.RLock()

    def _sync_indexes_for_document(self, old_chunk_ids: List[int], stored_chunks: List[Any]) -> None:
        if self.vector_store is None and self.bm25_store is None:
            return
        with self._index_lock:
            if old_chunk_ids:
                if self.vector_store is not None:
                    self.vector_store.remove_ids(old_chunk_ids)
                if self.bm25_store is not None:
                    self.bm25_store.remove_ids(old_chunk_ids)

            if stored_chunks:
                if self.vector_store is not None:
                    vectors = np.vstack(
                        [
                            bytes_to_vector(c.embedding_blob, c.embedding_dim)
                            for c in stored_chunks
                            if c.embedding_blob is not None and c.embedding_dim
                        ]
                    )
                    ids = [
                        c.id
                        for c in stored_chunks
                        if c.embedding_blob is not None and c.embedding_dim
                    ]
                    if ids:
                        self.vector_store.add_vectors(ids, vectors)
                if self.bm25_store is not None:
                    self.bm25_store.add_chunks([(c.id, c.content) for c in stored_chunks])

    def _chunk_and_embed_segments(
        self,
        *,
        doc_id: int,
        doc_name: str,
        job_id: int,
        segments: List[SegmentRecord],
        chunk_size: int,
        chunk_overlap: int,
        force_reembed: bool,
    ) -> tuple[int, int, int, str]:
        self.doc_repo.update_job(job_id, status="chunking", progress_pct=55)
        chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunk_dicts = chunker.split_segments(
            segments, document_id=doc_id, document_name=doc_name
        )
        if not chunk_dicts:
            raise IngestionError(f"Document '{doc_name}' produced zero token chunks.")

        self.doc_repo.update_job(job_id, status="embedding", progress_pct=80)
        try:
            batch_result = self.embedding_service.generate_and_attach_embeddings(
                chunk_dicts, force_reembed=force_reembed
            )
        except EmbeddingError:
            self.doc_repo.replace_document_chunks(doc_id, doc_name, chunk_dicts)
            raise

        old_chunk_ids = self.doc_repo.get_chunk_ids_for_documents([doc_id])
        stored_chunks = self.doc_repo.replace_document_chunks(doc_id, doc_name, chunk_dicts)
        self._sync_indexes_for_document(old_chunk_ids, stored_chunks)

        embedded_count = sum(
            1 for c in stored_chunks if c.embedding_status in ("completed", "reused")
        )
        return len(stored_chunks), embedded_count, batch_result.dimension, batch_result.model_name

    def process_document_sync(self, doc_id: int, job_id: int) -> None:
        doc = self.doc_repo.get_by_id(doc_id)
        if not doc:
            logger.warning("Ingestion skipped: document id=%d does not exist.", doc_id)
            return

        file_path = Path(doc.stored_path)
        logger.info("Starting ingestion for document id=%d (%s)", doc_id, doc.filename)

        try:
            self.doc_repo.update_document_status(
                doc_id, status="processing", embedding_status="processing"
            )
            self.doc_repo.update_job(job_id, status="extracting", progress_pct=25, started=True)

            extracted = extract_document(file_path, doc.file_type)
            if not extracted:
                raise IngestionError(f"Document '{doc.filename}' produced zero readable segments.")

            segment_rows = [
                {
                    "content": seg.text,
                    "word_count": len(seg.text.split()),
                    "page_number": seg.page_number,
                    "section_label": seg.section_label,
                    "metadata": seg.metadata,
                }
                for seg in extracted
            ]
            stored_segments = self.doc_repo.replace_document_segments(doc_id, segment_rows)

            if not self.doc_repo.get_by_id(doc_id):
                logger.info("Document id=%d deleted mid-extraction; skipping Phase 2.", doc_id)
                return

            chunk_count, embedded_count, emb_dim, emb_model = self._chunk_and_embed_segments(
                doc_id=doc_id,
                doc_name=doc.filename,
                job_id=job_id,
                segments=stored_segments,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                force_reembed=False,
            )

            doc_metadata, page_count, word_count, char_count = _build_document_metadata(
                file_type=doc.file_type,
                mime_type=doc.mime_type,
                segments=extracted,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                chunk_count=chunk_count,
                embedding_model=emb_model,
                embedding_dim=emb_dim,
            )

            self.doc_repo.update_document_status(
                doc_id,
                status="processed",
                page_count=page_count,
                word_count=word_count,
                character_count=char_count,
                segment_count=len(stored_segments),
                chunk_count=chunk_count,
                embedded_chunk_count=embedded_count,
                embedding_status="completed",
                metadata=doc_metadata,
                error_message=None,
            )
            self.doc_repo.update_job(
                job_id, status="completed", progress_pct=100, completed=True
            )
            logger.info(
                "Processed document id=%d (%s): %d segments -> %d chunks (%d-d embeddings).",
                doc_id,
                doc.filename,
                len(stored_segments),
                chunk_count,
                emb_dim,
            )
        except Exception as exc:
            logger.exception("Ingestion/embedding failed for document id=%d: %s", doc_id, exc)
            self.doc_repo.update_document_status(
                doc_id,
                status="failed",
                embedding_status="failed",
                error_message=str(exc),
            )
            self.doc_repo.update_job(
                job_id, status="failed", progress_pct=100, completed=True, error_detail=str(exc)
            )

    async def process_document(self, doc_id: int, job_id: int) -> None:
        await asyncio.to_thread(self.process_document_sync, doc_id, job_id)

    def reprocess_document_sync(
        self,
        doc_id: int,
        *,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        force_reembed: bool = False,
    ) -> Dict[str, Any]:
        doc = self.doc_repo.get_by_id(doc_id)
        if not doc:
            raise DocumentNotFoundError(f"Document {doc_id} not found.")

        eff_size = chunk_size or self.settings.chunk_size
        eff_overlap = self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap

        segments = self.doc_repo.get_document_segments(doc_id)
        if not segments:
            file_path = Path(doc.stored_path)
            if not file_path.exists():
                raise IngestionError(
                    f"Cannot reprocess document id={doc_id}: no stored segments or raw file found."
                )
            extracted = extract_document(file_path, doc.file_type)
            segment_rows = [
                {
                    "content": seg.text,
                    "word_count": len(seg.text.split()),
                    "page_number": seg.page_number,
                    "section_label": seg.section_label,
                    "metadata": seg.metadata,
                }
                for seg in extracted
            ]
            segments = self.doc_repo.replace_document_segments(doc_id, segment_rows)

        with self.doc_repo.db.connection() as conn:
            job_cursor = conn.execute(
                "INSERT INTO ingestion_jobs (document_id, status, progress_pct) VALUES (?, 'queued', 0)",
                (doc_id,),
            )
            job_id = job_cursor.lastrowid

        try:
            self.doc_repo.update_document_status(
                doc_id, status="processing", embedding_status="processing"
            )
            self.doc_repo.update_job(job_id, status="chunking", progress_pct=40, started=True)

            chunker = DocumentChunker(chunk_size=eff_size, chunk_overlap=eff_overlap)
            chunk_dicts = chunker.split_segments(
                segments, document_id=doc_id, document_name=doc.filename
            )
            if not chunk_dicts:
                raise IngestionError(f"Document '{doc.filename}' produced zero chunks.")

            self.doc_repo.update_job(job_id, status="embedding", progress_pct=75)
            try:
                batch_result = self.embedding_service.generate_and_attach_embeddings(
                    chunk_dicts, force_reembed=force_reembed
                )
            except EmbeddingError:
                self.doc_repo.replace_document_chunks(doc_id, doc.filename, chunk_dicts)
                raise

            old_chunk_ids = self.doc_repo.get_chunk_ids_for_documents([doc_id])
            stored_chunks = self.doc_repo.replace_document_chunks(doc_id, doc.filename, chunk_dicts)
            self._sync_indexes_for_document(old_chunk_ids, stored_chunks)

            embedded_count = sum(
                1 for c in stored_chunks if c.embedding_status in ("completed", "reused")
            )

            updated_meta = dict(doc.metadata)
            updated_meta.update(
                {
                    "chunk_count": len(stored_chunks),
                    "chunk_size_tokens": eff_size,
                    "chunk_overlap_tokens": eff_overlap,
                    "embedding_model": batch_result.model_name,
                    "embedding_dim": batch_result.dimension,
                }
            )
            self.doc_repo.update_document_status(
                doc_id,
                status="processed",
                segment_count=len(segments),
                chunk_count=len(stored_chunks),
                embedded_chunk_count=embedded_count,
                embedding_status="completed",
                metadata=updated_meta,
                error_message=None,
            )
            self.doc_repo.update_job(job_id, status="completed", progress_pct=100, completed=True)

            return {
                "document_id": doc_id,
                "chunk_count": len(stored_chunks),
                "newly_embedded": batch_result.newly_embedded,
                "reused_from_cache": batch_result.reused_from_cache,
                "embedding_dim": batch_result.dimension,
                "embedding_model": batch_result.model_name,
            }
        except Exception as exc:
            self.doc_repo.update_document_status(
                doc_id, status="failed", embedding_status="failed", error_message=str(exc)
            )
            self.doc_repo.update_job(
                job_id, status="failed", progress_pct=100, completed=True, error_detail=str(exc)
            )
            raise

    async def reprocess_document(
        self,
        doc_id: int,
        *,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        force_reembed: bool = False,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self.reprocess_document_sync,
            doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_reembed=force_reembed,
        )

    def delete_document_sync(self, doc_id: int) -> bool:
        doc = self.doc_repo.get_by_id(doc_id)
        if not doc:
            return False

        with self._index_lock:
            chunk_ids = self.doc_repo.delete_document(doc_id)
            if chunk_ids:
                if self.vector_store is not None:
                    self.vector_store.remove_ids(chunk_ids)
                if self.bm25_store is not None:
                    self.bm25_store.remove_ids(chunk_ids)

        file_path = Path(doc.stored_path)
        if file_path.exists():
            try:
                file_path.unlink()
            except OSError as exc:
                logger.warning("Failed to delete raw file %s: %s", file_path, exc)

        logger.info("Deleted document id=%d (%s) from SQLite, indexes, and disk.", doc_id, doc.filename)
        return True

    async def delete_document(self, doc_id: int) -> bool:
        return await asyncio.to_thread(self.delete_document_sync, doc_id)
