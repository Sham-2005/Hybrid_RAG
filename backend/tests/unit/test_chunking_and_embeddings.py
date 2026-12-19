"""Unit tests for Phase 2 token chunking, overlap, metadata preservation, and embedding persistence."""

from pathlib import Path
import numpy as np
import pytest

from app.core.exceptions import EmbeddingError
from app.db.database import Database
from app.db.repositories import DocumentRepository
from app.ingestion.chunker import DocumentChunker, count_tokens
from app.ingestion.extractors import ExtractedSegment
from app.ml.embedding_service import EmbeddingService, bytes_to_vector
from app.ml.model_registry import ModelRegistry


def test_chunker_respects_500_token_size_100_overlap_and_metadata():
    words = [f"token{i}" for i in range(1150)]
    segments = [
        ExtractedSegment(
            text=" ".join(words[:700]),
            page_number=1,
            section_label="Page 1",
            metadata={"source_type": "pdf"},
        ),
        ExtractedSegment(
            text=" ".join(words[700:]),
            page_number=2,
            section_label="Page 2",
            metadata={"source_type": "pdf"},
        ),
    ]

    chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.split_segments(segments, document_id=7, document_name="manual.pdf")

    assert len(chunks) == 3
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2]
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 1
    assert chunks[2]["page_number"] == 2

    for chunk in chunks:
        assert chunk["document_id"] == 7
        assert chunk["document_name"] == "manual.pdf"
        assert chunk["chunk_id"]
        assert chunk["embedding_status"] == "pending"
        assert 0 < chunk["token_count"] <= 500
        assert count_tokens(chunk["chunk_content"]) == chunk["token_count"]

    # Verify ~100-token overlap between chunk 0 and chunk 1 (from Page 1)
    tokens_0 = chunks[0]["chunk_content"].split()
    tokens_1 = chunks[1]["chunk_content"].split()
    shared = set(tokens_0) & set(tokens_1)
    assert len(shared) >= 90


def test_embedding_service_batch_persistence_normalization_and_dedup(tmp_path: Path):
    db = Database(tmp_path / "phase2.db")
    db.init_schema()
    doc_repo = DocumentRepository(db)

    doc, _ = doc_repo.create_document_with_job(
        filename="sample.txt",
        stored_path=str(tmp_path / "sample.txt"),
        file_type="txt",
        mime_type="text/plain",
        file_size_bytes=200,
        sha256_hash="phase2_unit_hash",
    )

    registry = ModelRegistry(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        reranker_model_name="BAAI/bge-reranker-base",
        device="cpu",
    )
    service = EmbeddingService(
        doc_repo=doc_repo,
        model_registry=registry,
        batch_size=2,
        normalize=True,
    )

    # Create 4 chunks across 2 batches, including one identical duplicate text
    segments = [
        ExtractedSegment(text="Retrievo AI generates local embeddings.", page_number=1),
        ExtractedSegment(text="SQLite stores vectors persistently as float32 blobs.", page_number=2),
        ExtractedSegment(text="Retrievo AI generates local embeddings.", page_number=3),
        ExtractedSegment(text="LangChain splitters preserve token overlap cleanly.", page_number=4),
    ]
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.split_segments(segments, document_id=doc.id, document_name="sample.txt")

    result = service.generate_and_attach_embeddings(chunks)
    assert result.dimension == 384
    assert result.newly_embedded == 3
    assert result.reused_from_cache == 1

    stored = doc_repo.replace_document_chunks(doc.id, "sample.txt", chunks)
    assert len(stored) == 4
    for row in stored:
        assert row.embedding_dim == 384
        assert row.embedding_blob is not None
        vec = bytes_to_vector(row.embedding_blob, 384)
        assert vec.shape == (384,)
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)

    # Re-run on unchanged content -> 100% reused from SQLite, 0 newly encoded
    chunks_second = chunker.split_segments(segments, document_id=doc.id, document_name="sample.txt")
    second_result = service.generate_and_attach_embeddings(chunks_second)
    assert second_result.newly_embedded == 0
    assert second_result.reused_from_cache == 4


def test_embedding_service_handles_model_error_cleanly(tmp_path: Path):
    db = Database(tmp_path / "err.db")
    db.init_schema()
    doc_repo = DocumentRepository(db)

    class BrokenRegistry:
        embedding_model_name = "broken-model"
        embedding_dimension = 384

        def load_embedder(self):
            raise RuntimeError("Simulated local model load failure")

    service = EmbeddingService(doc_repo=doc_repo, model_registry=BrokenRegistry(), batch_size=2)
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.split_segments(
        [ExtractedSegment(text="Test error path.", page_number=1)],
        document_id=1,
        document_name="err.txt",
    )

    with pytest.raises(EmbeddingError, match="Simulated local model load failure"):
        service.generate_and_attach_embeddings(chunks)

    assert chunks[0]["embedding_status"] == "failed"
    assert "Simulated local model load failure" in chunks[0]["embedding_error"]
