"""Focused Phase 2 tests that do not download model weights."""

import numpy as np
import pytest

from app.core.exceptions import EmbeddingError
from app.db.models import SegmentRecord
from app.ingestion.chunker import DocumentChunker, count_tokens
from app.ml.embedding_service import EmbeddingService, bytes_to_vector


def _segment(text: str, page: int = 3) -> SegmentRecord:
    return SegmentRecord(
        id=1, document_id=7, segment_index=0, content=text,
        word_count=len(text.split()), page_number=page,
        section_label="Overview", metadata={"source": "phase1"}, filename="guide.txt",
    )


def test_chunk_boundaries_overlap_and_metadata():
    text = " ".join(f"word{i}" for i in range(12))
    chunks = DocumentChunker(chunk_size=5, chunk_overlap=2).split_segments(
        [_segment(text)], document_id=7, document_name="guide.txt"
    )

    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(count_tokens(c["chunk_content"]) <= 5 for c in chunks)
    assert chunks[0]["chunk_content"].split()[-2:] == chunks[1]["chunk_content"].split()[:2]
    assert all(c["document_id"] == 7 and c["document_name"] == "guide.txt" for c in chunks)
    assert all(c["page_number"] == 3 and c["metadata"]["source"] == "phase1" for c in chunks)
    assert all(c["embedding_status"] == "pending" and c["chunk_id"] for c in chunks)


class _FakeModel:
    def encode(self, texts, **kwargs):
        return np.tile(np.array([[3.0, 4.0]], dtype=np.float32), (len(texts), 1))


class _FakeRegistry:
    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension = 2

    def load_embedder(self):
        return _FakeModel()


class _FakeRepo:
    def __init__(self, cached=None):
        self.cached = cached or {}
        self.query = None

    def find_reusable_embeddings(self, hashes, model_name, *, normalized=None):
        self.query = (hashes, model_name, normalized)
        return self.cached


def _chunk(content, content_hash):
    return {"chunk_content": content, "content_hash": content_hash}


def test_batched_embeddings_are_normalized_and_duplicate_content_encoded_once():
    repo = _FakeRepo()
    service = EmbeddingService(doc_repo=repo, model_registry=_FakeRegistry(), batch_size=1)
    chunks = [_chunk("same text", "hash"), _chunk("same text", "hash")]

    result = service.generate_and_attach_embeddings(chunks)

    assert result.newly_embedded == 1
    assert result.reused_from_cache == 1
    assert result.dimension == 2
    assert repo.query[2] is True
    assert chunks[0]["embedding_status"] == "completed"
    assert chunks[1]["embedding_status"] == "reused"
    vector = bytes_to_vector(chunks[0]["embedding_blob"], 2)
    np.testing.assert_allclose(vector, [0.6, 0.8])
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_cached_embedding_reuse_preserves_normalization_mode():
    cached = {"hash": (np.array([0.6, 0.8], dtype=np.float32).tobytes(), 2, True)}
    repo = _FakeRepo(cached)
    service = EmbeddingService(
        doc_repo=repo, model_registry=_FakeRegistry(), normalize=False
    )
    chunk = _chunk("same text", "hash")

    service.generate_and_attach_embeddings([chunk])

    assert repo.query[2] is False
    assert chunk["embedding_status"] == "completed"


def test_embedding_shape_errors_are_marked_failed():
    class BadModel:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 3), dtype=np.float32)

    class BadRegistry(_FakeRegistry):
        def load_embedder(self):
            return BadModel()

    chunk = _chunk("bad vector", "bad")
    service = EmbeddingService(doc_repo=_FakeRepo(), model_registry=BadRegistry())
    with pytest.raises(EmbeddingError, match="shape mismatch"):
        service.generate_and_attach_embeddings([chunk])
    assert chunk["embedding_status"] == "failed"
    assert chunk["embedding_blob"] is None
