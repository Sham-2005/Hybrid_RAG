"""SQLite database connection management and full schema bootstrap (Phases 1–7)."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid                 TEXT NOT NULL UNIQUE,
    filename             TEXT NOT NULL,
    stored_path          TEXT NOT NULL,
    file_type            TEXT NOT NULL,
    mime_type            TEXT NOT NULL DEFAULT '',
    file_size_bytes      INTEGER NOT NULL,
    sha256_hash          TEXT NOT NULL UNIQUE,
    status               TEXT NOT NULL DEFAULT 'pending',
    page_count           INTEGER,
    word_count           INTEGER NOT NULL DEFAULT 0,
    character_count      INTEGER NOT NULL DEFAULT 0,
    segment_count        INTEGER NOT NULL DEFAULT 0,
    chunk_count          INTEGER NOT NULL DEFAULT 0,
    embedded_chunk_count INTEGER NOT NULL DEFAULT 0,
    embedding_status     TEXT NOT NULL DEFAULT 'pending',
    metadata_json        TEXT NOT NULL DEFAULT '{}',
    error_message        TEXT,
    created_at           TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at           TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS document_segments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id     INTEGER NOT NULL,
    segment_index   INTEGER NOT NULL,
    content         TEXT NOT NULL,
    word_count      INTEGER NOT NULL DEFAULT 0,
    page_number     INTEGER,
    section_label   TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
    UNIQUE (document_id, segment_index)
);

CREATE INDEX IF NOT EXISTS idx_segments_document_id ON document_segments(document_id);

CREATE TABLE IF NOT EXISTS chunks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id          TEXT NOT NULL UNIQUE,
    document_id       INTEGER NOT NULL,
    document_name     TEXT NOT NULL DEFAULT '',
    chunk_index       INTEGER NOT NULL,
    content           TEXT NOT NULL,
    token_count       INTEGER NOT NULL DEFAULT 0,
    page_number       INTEGER,
    section_label     TEXT,
    content_hash      TEXT NOT NULL DEFAULT '',
    embedding_status  TEXT NOT NULL DEFAULT 'pending',
    embedding_model   TEXT,
    embedding_dim     INTEGER,
    embedding_blob    BLOB,
    is_normalized     INTEGER NOT NULL DEFAULT 1,
    embedding_error   TEXT,
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at        TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash, embedding_model);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id     INTEGER NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued',
    progress_pct    INTEGER NOT NULL DEFAULT 0,
    started_at      TEXT,
    completed_at    TEXT,
    error_detail    TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid            TEXT NOT NULL UNIQUE,
    title           TEXT NOT NULL DEFAULT 'New Conversation',
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    citations_json  TEXT NOT NULL DEFAULT '[]',
    model_name      TEXT,
    latency_ms      INTEGER,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_query_logs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          INTEGER,
    query_text          TEXT NOT NULL,
    document_filter     TEXT,
    vector_top_k        INTEGER NOT NULL,
    bm25_top_k          INTEGER NOT NULL,
    rerank_top_n        INTEGER NOT NULL,
    retrieval_ms        INTEGER NOT NULL,
    rerank_ms           INTEGER NOT NULL,
    generation_ms       INTEGER NOT NULL,
    total_ms            INTEGER NOT NULL,
    status              TEXT NOT NULL,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS evaluation_queries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    query_key       TEXT NOT NULL UNIQUE,
    query_text      TEXT NOT NULL,
    expected_answer TEXT,
    rationale       TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS evaluation_judgments (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id            INTEGER NOT NULL,
    chunk_uuid          TEXT NOT NULL,
    relevance           INTEGER NOT NULL CHECK (relevance BETWEEN 0 AND 3),
    judgment_rationale  TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (query_id) REFERENCES evaluation_queries(id) ON DELETE CASCADE,
    UNIQUE (query_id, chunk_uuid)
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id            TEXT PRIMARY KEY,
    status            TEXT NOT NULL DEFAULT 'queued',
    query_count       INTEGER NOT NULL DEFAULT 0,
    top_k             INTEGER NOT NULL,
    candidate_count   INTEGER NOT NULL,
    answer_evaluation INTEGER NOT NULL DEFAULT 1,
    evaluator_model   TEXT,
    config_json       TEXT NOT NULL DEFAULT '{}',
    error_message     TEXT,
    started_at        TEXT,
    completed_at      TEXT,
    created_at        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS evaluation_run_queries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    query_id        INTEGER NOT NULL,
    query_key       TEXT NOT NULL,
    query_text      TEXT NOT NULL,
    expected_answer TEXT,
    judgments_json  TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             TEXT NOT NULL,
    query_id           INTEGER NOT NULL,
    experiment         TEXT NOT NULL,
    ranking_json       TEXT,
    metrics_json       TEXT,
    retrieval_ms       INTEGER,
    rerank_ms          INTEGER,
    generation_ms      INTEGER,
    end_to_end_ms      INTEGER,
    answer_text        TEXT,
    faithfulness_score REAL,
    answer_relevance   REAL,
    judge_details_json TEXT,
    failure_reason     TEXT,
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, query_id, experiment)
);
"""

_DOCUMENT_MIGRATION_COLUMNS = {
    "mime_type": "TEXT NOT NULL DEFAULT ''",
    "page_count": "INTEGER",
    "word_count": "INTEGER NOT NULL DEFAULT 0",
    "character_count": "INTEGER NOT NULL DEFAULT 0",
    "segment_count": "INTEGER NOT NULL DEFAULT 0",
    "embedded_chunk_count": "INTEGER NOT NULL DEFAULT 0",
    "embedding_status": "TEXT NOT NULL DEFAULT 'pending'",
    "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
}

_CHUNK_MIGRATION_COLUMNS = {
    "chunk_id": "TEXT NOT NULL DEFAULT ''",
    "document_name": "TEXT NOT NULL DEFAULT ''",
    "content_hash": "TEXT NOT NULL DEFAULT ''",
    "embedding_status": "TEXT NOT NULL DEFAULT 'pending'",
    "embedding_model": "TEXT",
    "embedding_dim": "INTEGER",
    "embedding_blob": "BLOB",
    "is_normalized": "INTEGER NOT NULL DEFAULT 1",
    "embedding_error": "TEXT",
    "updated_at": "TEXT NOT NULL DEFAULT ''",
}


class Database:
    """Thread-safe SQLite database wrapper using WAL mode and foreign keys."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection."""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create database tables, indexes, and apply lightweight column migrations."""
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
            for table, migrations in (
                ("documents", _DOCUMENT_MIGRATION_COLUMNS),
                ("chunks", _CHUNK_MIGRATION_COLUMNS),
            ):
                existing_cols = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                for col_name, col_def in migrations.items():
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
