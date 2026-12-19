"""Parameterized SQLite repositories for documents, segments, chunks, chat, and evaluation."""

import json
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence
import uuid

from app.db.database import Database
from app.db.models import ChunkRecord, DocumentRecord, IngestionJobRecord, SegmentRecord


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    keys = row.keys()
    return DocumentRecord(
        id=row["id"],
        uuid=row["uuid"],
        filename=row["filename"],
        stored_path=row["stored_path"],
        file_type=row["file_type"],
        mime_type=row["mime_type"] or "",
        file_size_bytes=row["file_size_bytes"],
        sha256_hash=row["sha256_hash"],
        status=row["status"],
        page_count=row["page_count"],
        word_count=row["word_count"] or 0,
        character_count=row["character_count"] or 0,
        segment_count=row["segment_count"] if "segment_count" in keys and row["segment_count"] is not None else 0,
        chunk_count=row["chunk_count"] or 0,
        embedded_chunk_count=(
            row["embedded_chunk_count"]
            if "embedded_chunk_count" in keys and row["embedded_chunk_count"] is not None
            else 0
        ),
        embedding_status=(
            row["embedding_status"] if "embedding_status" in keys and row["embedding_status"] else "pending"
        ),
        metadata=json.loads(row["metadata_json"] or "{}"),
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_segment(row: sqlite3.Row) -> SegmentRecord:
    keys = row.keys()
    return SegmentRecord(
        id=row["id"],
        document_id=row["document_id"],
        segment_index=row["segment_index"],
        content=row["content"],
        word_count=row["word_count"],
        page_number=row["page_number"],
        section_label=row["section_label"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        filename=row["filename"] if "filename" in keys else None,
        created_at=row["created_at"] if "created_at" in keys else None,
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    keys = row.keys()
    return ChunkRecord(
        id=row["id"],
        chunk_id=row["chunk_id"] or str(row["id"]),
        document_id=row["document_id"],
        document_name=row["document_name"] or (row["filename"] if "filename" in keys else "") or "",
        chunk_index=row["chunk_index"],
        content=row["content"],
        token_count=row["token_count"],
        page_number=row["page_number"],
        section_label=row["section_label"],
        content_hash=row["content_hash"] or "",
        embedding_status=row["embedding_status"] or "pending",
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        embedding_blob=row["embedding_blob"],
        is_normalized=bool(row["is_normalized"]) if row["is_normalized"] is not None else True,
        embedding_error=row["embedding_error"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        filename=row["filename"] if "filename" in keys else row["document_name"],
        file_type=row["file_type"] if "file_type" in keys else None,
        created_at=row["created_at"] if "created_at" in keys else None,
        updated_at=row["updated_at"] if "updated_at" in keys else None,
    )


def _row_to_job(row: sqlite3.Row) -> IngestionJobRecord:
    return IngestionJobRecord(
        id=row["id"],
        document_id=row["document_id"],
        status=row["status"],
        progress_pct=row["progress_pct"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        error_detail=row["error_detail"],
    )


class DocumentRepository:
    """CRUD operations for documents, segments, chunks, and persisted embeddings."""

    def __init__(self, db: Database):
        self.db = db

    def get_by_hash(self, sha256_hash: str) -> Optional[DocumentRecord]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256_hash = ?",
                (sha256_hash,),
            ).fetchone()
            return _row_to_document(row) if row else None

    def get_by_id(self, doc_id: int) -> Optional[DocumentRecord]:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return _row_to_document(row) if row else None

    def list_documents(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[List[DocumentRecord], int]:
        with self.db.connection() as conn:
            where = "WHERE status = ?" if status else ""
            params: List[Any] = [status] if status else []
            total = conn.execute(f"SELECT COUNT(*) FROM documents {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM documents {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return [_row_to_document(r) for r in rows], total

    def create_document_with_job(
        self,
        *,
        filename: str,
        stored_path: str,
        file_type: str,
        mime_type: str,
        file_size_bytes: int,
        sha256_hash: str,
    ) -> tuple[DocumentRecord, IngestionJobRecord]:
        doc_uuid = str(uuid.uuid4())
        with self.db.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    uuid, filename, stored_path, file_type, mime_type, file_size_bytes, sha256_hash, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (doc_uuid, filename, stored_path, file_type, mime_type, file_size_bytes, sha256_hash),
            )
            doc_id = cursor.lastrowid
            job_cursor = conn.execute(
                "INSERT INTO ingestion_jobs (document_id, status, progress_pct) VALUES (?, 'queued', 0)",
                (doc_id,),
            )
            doc_row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            job_row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_cursor.lastrowid,)
            ).fetchone()
            return _row_to_document(doc_row), _row_to_job(job_row)

    def update_document_status(
        self,
        doc_id: int,
        *,
        status: str,
        page_count: Optional[int] = None,
        word_count: Optional[int] = None,
        character_count: Optional[int] = None,
        segment_count: Optional[int] = None,
        chunk_count: Optional[int] = None,
        embedded_chunk_count: Optional[int] = None,
        embedding_status: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self.db.connection() as conn:
            sets = ["status = ?", "error_message = ?", "updated_at = datetime('now')"]
            params: List[Any] = [status, error_message]

            optional_fields = {
                "page_count": page_count,
                "word_count": word_count,
                "character_count": character_count,
                "segment_count": segment_count,
                "chunk_count": chunk_count,
                "embedded_chunk_count": embedded_chunk_count,
                "embedding_status": embedding_status,
            }
            for col, val in optional_fields.items():
                if val is not None:
                    sets.append(f"{col} = ?")
                    params.append(val)

            if metadata is not None:
                sets.append("metadata_json = ?")
                params.append(json.dumps(metadata))

            params.append(doc_id)
            conn.execute(f"UPDATE documents SET {', '.join(sets)} WHERE id = ?", params)

    def update_job(
        self,
        job_id: int,
        *,
        status: str,
        progress_pct: int,
        started: bool = False,
        completed: bool = False,
        error_detail: Optional[str] = None,
    ) -> None:
        with self.db.connection() as conn:
            sets = ["status = ?", "progress_pct = ?", "error_detail = ?"]
            params: List[Any] = [status, progress_pct, error_detail]
            if started:
                sets.append("started_at = COALESCE(started_at, datetime('now'))")
            if completed:
                sets.append("completed_at = datetime('now')")
            params.append(job_id)
            conn.execute(f"UPDATE ingestion_jobs SET {', '.join(sets)} WHERE id = ?", params)

    def get_latest_job(self, doc_id: int) -> Optional[IngestionJobRecord]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE document_id = ? ORDER BY id DESC LIMIT 1",
                (doc_id,),
            ).fetchone()
            return _row_to_job(row) if row else None

    def replace_document_segments(
        self, doc_id: int, segments: Sequence[Dict[str, Any]]
    ) -> List[SegmentRecord]:
        with self.db.connection() as conn:
            conn.execute("DELETE FROM document_segments WHERE document_id = ?", (doc_id,))
            inserted_ids: List[int] = []
            for idx, item in enumerate(segments):
                cursor = conn.execute(
                    """
                    INSERT INTO document_segments (
                        document_id, segment_index, content, word_count, page_number, section_label, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        idx,
                        item["content"],
                        item.get("word_count", len(item["content"].split())),
                        item.get("page_number"),
                        item.get("section_label"),
                        json.dumps(item.get("metadata", {})),
                    ),
                )
                inserted_ids.append(cursor.lastrowid)

            if not inserted_ids:
                return []

            placeholders = ",".join("?" for _ in inserted_ids)
            rows = conn.execute(
                f"""
                SELECT s.*, d.filename
                FROM document_segments s
                JOIN documents d ON d.id = s.document_id
                WHERE s.id IN ({placeholders})
                ORDER BY s.segment_index ASC
                """,
                inserted_ids,
            ).fetchall()
            return [_row_to_segment(r) for r in rows]

    def get_document_segments(self, doc_id: int) -> List[SegmentRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT s.*, d.filename
                FROM document_segments s
                JOIN documents d ON d.id = s.document_id
                WHERE s.document_id = ?
                ORDER BY s.segment_index ASC
                """,
                (doc_id,),
            ).fetchall()
            return [_row_to_segment(r) for r in rows]

    def find_reusable_embeddings(
        self,
        content_hashes: Sequence[str],
        model_name: str,
        *,
        normalized: Optional[bool] = None,
    ) -> Dict[str, tuple[bytes, int, bool]]:
        unique_hashes = list({h for h in content_hashes if h})
        if not unique_hashes:
            return {}
        placeholders = ",".join("?" for _ in unique_hashes)
        params: List[Any] = [*unique_hashes, model_name]
        norm_clause = ""
        if normalized is not None:
            norm_clause = "AND is_normalized = ?"
            params.append(1 if normalized else 0)

        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT content_hash, embedding_blob, embedding_dim, is_normalized
                FROM chunks
                WHERE content_hash IN ({placeholders})
                  AND embedding_model = ?
                  AND embedding_blob IS NOT NULL
                  AND embedding_status IN ('completed', 'reused')
                  {norm_clause}
                GROUP BY content_hash
                """,
                params,
            ).fetchall()
            return {
                r["content_hash"]: (
                    bytes(r["embedding_blob"]),
                    int(r["embedding_dim"]),
                    bool(r["is_normalized"]),
                )
                for r in rows
            }

    def replace_document_chunks(
        self, doc_id: int, doc_name: str, chunks: Sequence[Dict[str, Any]]
    ) -> List[ChunkRecord]:
        with self.db.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            inserted_ids: List[int] = []
            for item in chunks:
                cursor = conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, document_name, chunk_index, content, token_count,
                        page_number, section_label, content_hash, embedding_status, embedding_model,
                        embedding_dim, embedding_blob, is_normalized, embedding_error, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["chunk_id"],
                        doc_id,
                        doc_name,
                        item["chunk_index"],
                        item["chunk_content"],
                        item["token_count"],
                        item.get("page_number"),
                        item.get("section_label"),
                        item["content_hash"],
                        item.get("embedding_status", "pending"),
                        item.get("embedding_model"),
                        item.get("embedding_dim"),
                        item.get("embedding_blob"),
                        1 if item.get("is_normalized", True) else 0,
                        item.get("embedding_error"),
                        json.dumps(item.get("metadata", {})),
                    ),
                )
                inserted_ids.append(cursor.lastrowid)

            if not inserted_ids:
                return []

            placeholders = ",".join("?" for _ in inserted_ids)
            rows = conn.execute(
                f"""
                SELECT c.*, d.filename, d.file_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})
                ORDER BY c.chunk_index ASC
                """,
                inserted_ids,
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def list_document_chunks(
        self, doc_id: int, *, limit: int = 100, offset: int = 0
    ) -> tuple[List[ChunkRecord], int]:
        with self.db.connection() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_id,)
            ).fetchone()[0]
            rows = conn.execute(
                """
                SELECT c.*, d.filename, d.file_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.document_id = ?
                ORDER BY c.chunk_index ASC
                LIMIT ? OFFSET ?
                """,
                (doc_id, limit, offset),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows], total

    def get_chunk_ids_for_documents(self, doc_ids: Sequence[int]) -> List[int]:
        if not doc_ids:
            return []
        placeholders = ",".join("?" for _ in doc_ids)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT id FROM chunks WHERE document_id IN ({placeholders})",
                list(doc_ids),
            ).fetchall()
            return [r["id"] for r in rows]

    def get_chunks_by_ids(self, chunk_ids: Iterable[int]) -> Dict[int, ChunkRecord]:
        id_list = list(chunk_ids)
        if not id_list:
            return {}
        placeholders = ",".join("?" for _ in id_list)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, d.filename, d.file_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})
                """,
                id_list,
            ).fetchall()
            return {r["id"]: _row_to_chunk(r) for r in rows}

    def get_all_active_chunks(self) -> List[ChunkRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.*, d.filename, d.file_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.status IN ('processed', 'indexed')
                ORDER BY c.id ASC
                """
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def delete_document(self, doc_id: int) -> List[int]:
        """Delete document and return removed integer chunk IDs for index cleanup."""
        with self.db.connection() as conn:
            chunk_rows = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?", (doc_id,)
            ).fetchall()
            chunk_ids = [r["id"] for r in chunk_rows]
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return chunk_ids

    def get_document_stats(self) -> Dict[str, Any]:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    SUM(CASE WHEN status IN ('processed', 'indexed') THEN 1 ELSE 0 END) AS processed_documents,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_documents,
                    COALESCE(SUM(segment_count), 0) AS total_segments,
                    COALESCE(SUM(chunk_count), 0) AS total_chunks,
                    COALESCE(SUM(embedded_chunk_count), 0) AS total_embedded_chunks,
                    COALESCE(SUM(word_count), 0) AS total_words
                FROM documents
                """
            ).fetchone()
            return {
                "total_documents": row["total_documents"] or 0,
                "processed_documents": row["processed_documents"] or 0,
                "failed_documents": row["failed_documents"] or 0,
                "total_segments": row["total_segments"] or 0,
                "total_chunks": row["total_chunks"] or 0,
                "total_embedded_chunks": row["total_embedded_chunks"] or 0,
                "total_words": row["total_words"] or 0,
            }


class ChatRepository:
    """CRUD operations for chat sessions, messages, and query latency logs."""

    def __init__(self, db: Database):
        self.db = db

    def create_session(self, title: str = "New Conversation") -> Dict[str, Any]:
        session_uuid = str(uuid.uuid4())
        clean_title = (title or "New Conversation").strip()[:120]
        with self.db.connection() as conn:
            cursor = conn.execute(
                "INSERT INTO chat_sessions (uuid, title) VALUES (?, ?)",
                (session_uuid, clean_title),
            )
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return dict(row)

    def get_session_by_uuid(self, session_uuid: str) -> Optional[Dict[str, Any]]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE uuid = ?", (session_uuid,)
            ).fetchone()
            return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(
        self,
        *,
        session_id: int,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        model_name: Optional[str] = None,
        latency_ms: Optional[int] = None,
    ) -> int:
        with self.db.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, citations_json, model_name, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    model_name,
                    latency_ms,
                ),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = datetime('now') WHERE id = ?",
                (session_id,),
            )
            return cursor.lastrowid

    def get_session_messages(
        self, session_id: int, *, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                    ) sub ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            results: List[Dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["citations"] = json.loads(item.pop("citations_json", "[]") or "[]")
                results.append(item)
            return results

    def delete_session(self, session_uuid: str) -> bool:
        with self.db.connection() as conn:
            cursor = conn.execute("DELETE FROM chat_sessions WHERE uuid = ?", (session_uuid,))
            return cursor.rowcount > 0

    def log_query(
        self,
        *,
        session_id: Optional[int],
        query_text: str,
        document_filter: Optional[List[int]],
        vector_top_k: int,
        bm25_top_k: int,
        rerank_top_n: int,
        retrieval_ms: int,
        rerank_ms: int,
        generation_ms: int,
        total_ms: int,
        status: str,
    ) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_query_logs (
                    session_id, query_text, document_filter, vector_top_k, bm25_top_k,
                    rerank_top_n, retrieval_ms, rerank_ms, generation_ms, total_ms, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    query_text,
                    json.dumps(document_filter) if document_filter else None,
                    vector_top_k,
                    bm25_top_k,
                    rerank_top_n,
                    retrieval_ms,
                    rerank_ms,
                    generation_ms,
                    total_ms,
                    status,
                ),
            )

    def get_stats(self) -> Dict[str, Any]:
        with self.db.connection() as conn:
            doc_stats = DocumentRepository(self.db).get_document_stats()
            recent_logs = conn.execute(
                "SELECT * FROM chat_query_logs ORDER BY id DESC LIMIT 20"
            ).fetchall()
            return {
                **doc_stats,
                "recent_queries": [dict(r) for r in recent_logs],
            }


class EvaluationRepository:
    """Persistence for human-judged evaluation queries, runs, and per-experiment results."""

    MINIMUM_QUERIES = 100

    def __init__(self, db: Database):
        self.db = db

    def import_judgments(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        if not rows:
            raise ValueError("Evaluation CSV contains no judgment rows.")

        chunk_ids_needed = {
            str(row.get("relevant_chunk_id", "")).strip()
            for row in rows
        }
        if "" in chunk_ids_needed:
            raise ValueError("Every row must contain a non-empty relevant_chunk_id.")

        with self.db.connection() as conn:
            placeholders = ",".join("?" for _ in chunk_ids_needed)
            present_rows = conn.execute(
                f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({placeholders})",
                list(chunk_ids_needed),
            ).fetchall()
            present_ids = {r["chunk_id"] for r in present_rows}
            missing = sorted(chunk_ids_needed - present_ids)
            if missing:
                raise ValueError(
                    f"Chunk ID(s) not present in current chunks table: {', '.join(missing[:5])}"
                )

            queries_seen = set()
            judgments_count = 0

            for row in rows:
                qkey = str(row.get("query_id", "")).strip()
                qtext = str(row.get("query", "")).strip()
                chunk_uuid = str(row.get("relevant_chunk_id", "")).strip()
                if not qkey or not qtext:
                    raise ValueError("Every row must include query_id and query.")
                try:
                    relevance = int(row.get("relevance", ""))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid relevance value for query '{qkey}'.") from exc
                if not (0 <= relevance <= 3):
                    raise ValueError(f"Relevance must be between 0 and 3 (got {relevance}).")

                expected_answer = (row.get("expected_answer") or "").strip() or None
                query_rationale = (row.get("query_rationale") or "").strip() or None
                judgment_rationale = (row.get("judgment_rationale") or "").strip() or None

                conn.execute(
                    """
                    INSERT INTO evaluation_queries (query_key, query_text, expected_answer, rationale)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(query_key) DO UPDATE SET
                        query_text = excluded.query_text,
                        expected_answer = COALESCE(excluded.expected_answer, evaluation_queries.expected_answer),
                        rationale = COALESCE(excluded.rationale, evaluation_queries.rationale),
                        updated_at = datetime('now')
                    """,
                    (qkey, qtext, expected_answer, query_rationale),
                )
                qrow = conn.execute(
                    "SELECT id FROM evaluation_queries WHERE query_key = ?", (qkey,)
                ).fetchone()
                qid = qrow["id"]
                queries_seen.add(qkey)

                conn.execute(
                    """
                    INSERT INTO evaluation_judgments (query_id, chunk_uuid, relevance, judgment_rationale)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(query_id, chunk_uuid) DO UPDATE SET
                        relevance = excluded.relevance,
                        judgment_rationale = COALESCE(excluded.judgment_rationale, evaluation_judgments.judgment_rationale)
                    """,
                    (qid, chunk_uuid, relevance, judgment_rationale),
                )
                judgments_count += 1

            return {"queries_imported": len(queries_seen), "judgments_imported": judgments_count}

    def get_dataset_summary(self) -> Dict[str, Any]:
        with self.db.connection() as conn:
            query_count = conn.execute("SELECT COUNT(*) FROM evaluation_queries").fetchone()[0]
            live_judgments = conn.execute(
                """
                SELECT j.query_id, COUNT(*) AS cnt
                FROM evaluation_judgments j
                JOIN chunks c ON c.chunk_id = j.chunk_uuid
                GROUP BY j.query_id
                """
            ).fetchall()
            judged_query_count = len(live_judgments)
            judgment_count = sum(r["cnt"] for r in live_judgments)
            return {
                "query_count": int(query_count),
                "judged_query_count": int(judged_query_count),
                "judgment_count": int(judgment_count),
                "minimum_queries": self.MINIMUM_QUERIES,
                "ready": judged_query_count >= self.MINIMUM_QUERIES,
            }

    def create_run(
        self,
        *,
        run_id: str,
        top_k: int,
        candidate_count: int,
        answer_evaluation: bool,
        evaluator_model: str,
        config: Dict[str, Any],
    ) -> None:
        with self.db.connection() as conn:
            queries = conn.execute(
                "SELECT id, query_key, query_text, expected_answer FROM evaluation_queries ORDER BY id ASC"
            ).fetchall()
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, status, query_count, top_k, candidate_count,
                    answer_evaluation, evaluator_model, config_json
                )
                VALUES (?, 'queued', ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    len(queries),
                    top_k,
                    candidate_count,
                    1 if answer_evaluation else 0,
                    evaluator_model,
                    json.dumps(config),
                ),
            )
            for q in queries:
                judgments = conn.execute(
                    """
                    SELECT j.chunk_uuid, j.relevance
                    FROM evaluation_judgments j
                    JOIN chunks c ON c.chunk_id = j.chunk_uuid
                    WHERE j.query_id = ?
                    """,
                    (q["id"],),
                ).fetchall()
                conn.execute(
                    """
                    INSERT INTO evaluation_run_queries (
                        run_id, query_id, query_key, query_text, expected_answer, judgments_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        q["id"],
                        q["query_key"],
                        q["query_text"],
                        q["expected_answer"],
                        json.dumps([{"chunk_uuid": r["chunk_uuid"], "relevance": r["relevance"]} for r in judgments]),
                    ),
                )

    def list_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row else None

    def update_run(
        self, run_id: str, *, status: str, error_message: Optional[str] = None
    ) -> None:
        with self.db.connection() as conn:
            sets = ["status = ?", "error_message = ?"]
            params: List[Any] = [status, error_message]
            if status == "running":
                sets.append("started_at = COALESCE(started_at, datetime('now'))")
            if status in ("completed", "completed_with_errors", "failed"):
                sets.append("completed_at = datetime('now')")
            params.append(run_id)
            conn.execute(f"UPDATE evaluation_runs SET {', '.join(sets)} WHERE run_id = ?", params)

    def list_run_queries(self, run_id: str) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_run_queries WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            results: List[Dict[str, Any]] = []
            for r in rows:
                results.append(
                    {
                        "id": r["query_id"],
                        "query_key": r["query_key"],
                        "query_text": r["query_text"],
                        "expected_answer": r["expected_answer"],
                        "judgments": json.loads(r["judgments_json"] or "[]"),
                    }
                )
            return results

    def add_run_result(
        self,
        *,
        run_id: str,
        query_id: int,
        experiment: str,
        ranking: Optional[List[Dict[str, Any]]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        retrieval_ms: Optional[int] = None,
        rerank_ms: Optional[int] = None,
        generation_ms: Optional[int] = None,
        end_to_end_ms: Optional[int] = None,
        answer_text: Optional[str] = None,
        faithfulness_score: Optional[float] = None,
        answer_relevance: Optional[float] = None,
        judge_details: Optional[Dict[str, Any]] = None,
        failure_reason: Optional[str] = None,
    ) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_results (
                    run_id, query_id, experiment, ranking_json, metrics_json,
                    retrieval_ms, rerank_ms, generation_ms, end_to_end_ms,
                    answer_text, faithfulness_score, answer_relevance, judge_details_json, failure_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    query_id,
                    experiment,
                    json.dumps(ranking) if ranking is not None else None,
                    json.dumps(metrics) if metrics is not None else None,
                    retrieval_ms,
                    rerank_ms,
                    generation_ms,
                    end_to_end_ms,
                    answer_text,
                    faithfulness_score,
                    answer_relevance,
                    json.dumps(judge_details) if judge_details is not None else None,
                    failure_reason,
                ),
            )

    def get_run_results(self, run_id: str) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT r.*, q.query_key, q.query_text
                FROM evaluation_results r
                JOIN evaluation_run_queries q
                  ON q.run_id = r.run_id AND q.query_id = r.query_id
                WHERE r.run_id = ?
                ORDER BY r.id ASC
                """,
                (run_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "run_id": r["run_id"],
                        "query_id": r["query_id"],
                        "query_key": r["query_key"],
                        "query_text": r["query_text"],
                        "experiment": r["experiment"],
                        "ranking": json.loads(r["ranking_json"]) if r["ranking_json"] else None,
                        "metrics": json.loads(r["metrics_json"]) if r["metrics_json"] else None,
                        "retrieval_ms": r["retrieval_ms"],
                        "rerank_ms": r["rerank_ms"],
                        "generation_ms": r["generation_ms"],
                        "end_to_end_ms": r["end_to_end_ms"],
                        "answer_text": r["answer_text"],
                        "faithfulness_score": r["faithfulness_score"],
                        "answer_relevance": r["answer_relevance"],
                        "judge_details": json.loads(r["judge_details_json"]) if r["judge_details_json"] else None,
                        "failure_reason": r["failure_reason"],
                    }
                )
            return out
