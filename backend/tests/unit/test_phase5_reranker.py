"""Cross-encoder ordering, batching, metadata, caching, and ranking metric tests."""

import asyncio
import math

import pytest

from app.core.exceptions import RerankerError
from app.ml.model_registry import ModelRegistry
from app.retrieval.metrics import evaluate_ranking
from app.retrieval.reranker import CrossEncoderReranker


def _candidate(rank, text):
    return type("Candidate", (), {
        "chunk_id": f"chunk-{rank}", "document_id": rank, "document_name": f"doc-{rank}.pdf",
        "filename": f"doc-{rank}.pdf", "content": text, "page_number": rank,
        "section_label": "Results", "vector_score": 0.9 - rank / 100,
        "vector_rank": rank, "bm25_score": 4.0 - rank,
        "bm25_rank": rank, "rrf_score": 1 / (60 + rank), "rrf_rank": rank,
        "rerank_score": None, "final_rank": None, "original_rank": None,
    })()


def test_cross_encoder_batches_candidates_and_preserves_original_and_new_ranks():
    class FakeRegistry:
        def __init__(self):
            self.calls = []

        def score_pairs(self, query, passages, *, batch_size):
            self.calls.append((query, list(passages), batch_size))
            scores = {"passage 1": 0.1, "passage 2": 0.9, "passage 3": 0.3,
                      "passage 4": 0.8, "passage 5": 0.2}
            return [scores[text] for text in passages]

    registry = FakeRegistry()
    candidates = [_candidate(i, f"passage {i}") for i in range(1, 6)]
    reranker = CrossEncoderReranker(registry, batch_size=2)
    original, top, elapsed = asyncio.run(
        reranker.rerank_with_details("query", candidates, top_n=3)
    )

    assert [hit.chunk_id for hit in original] == [f"chunk-{i}" for i in range(1, 6)]
    assert [hit.chunk_id for hit in top] == ["chunk-2", "chunk-4", "chunk-3"]
    assert [(hit.original_rank, hit.final_rank) for hit in top] == [(2, 1), (4, 2), (3, 3)]
    assert top[0].rerank_score == 0.9
    assert top[0].vector_score == candidates[1].vector_score
    assert [len(call[1]) for call in registry.calls] == [2, 2, 1]
    assert all(call[2] == 2 for call in registry.calls)
    assert elapsed >= 0
    assert all(hit.rerank_score is None for hit in candidates)


def test_reranker_errors_are_reported_and_scores_are_not_silently_coerced():
    class BrokenRegistry:
        def score_pairs(self, *args, **kwargs):
            raise OSError("model files unavailable")

    with pytest.raises(RerankerError, match="reranking failed"):
        asyncio.run(CrossEncoderReranker(BrokenRegistry()).rerank_with_details(
            "query", [_candidate(1, "passage")]
        ))

    class InvalidRegistry:
        def score_pairs(self, *args, **kwargs):
            return [math.nan]

    with pytest.raises(RerankerError, match="invalid relevance scores"):
        asyncio.run(CrossEncoderReranker(InvalidRegistry()).rerank_with_details(
            "query", [_candidate(1, "passage")]
        ))


def test_model_registry_caches_reranker_and_accepts_cpu(monkeypatch):
    calls = []
    predict_calls = []

    class FakeCrossEncoder:
        def __init__(self, name, **kwargs):
            calls.append((name, kwargs))

        def predict(self, pairs, **kwargs):
            predict_calls.append((pairs, kwargs))
            return [0.25 for _ in pairs]

    monkeypatch.setattr("app.ml.model_registry.CrossEncoder", FakeCrossEncoder)
    registry = ModelRegistry(
        embedding_model_name="local-embedder",
        reranker_model_name="BAAI/bge-reranker-base",
        device="cpu",
    )

    first = registry.load_reranker()
    second = registry.load_reranker()

    assert first is second
    assert registry.device == "cpu"
    assert registry.is_reranker_loaded
    assert len(calls) == 1
    assert calls[0][0] == "BAAI/bge-reranker-base"
    assert calls[0][1]["device"] == "cpu"
    assert registry.score_pairs("query", ["candidate"], batch_size=4) == [0.25]
    assert predict_calls[0][1]["batch_size"] == 4
    assert predict_calls[0][1]["apply_softmax"] is False


def test_retrieval_metrics_compare_dense_hybrid_and_reranked_orders():
    relevance = {"doc-c": 3, "doc-a": 1, "doc-b": 0, "doc-d": 0}
    vector_order = ["doc-a", "doc-b", "doc-c", "doc-d"]
    hybrid_order = ["doc-b", "doc-a", "doc-c", "doc-d"]
    reranked_order = ["doc-c", "doc-a", "doc-d", "doc-b"]

    vector_metrics = evaluate_ranking(vector_order, relevance, k=2, latency_ms=12)
    hybrid_metrics = evaluate_ranking(hybrid_order, relevance, k=2, latency_ms=18)
    reranked_metrics = evaluate_ranking(reranked_order, relevance, k=2, latency_ms=31)

    assert vector_metrics["precision_at_k"] == 0.5
    assert hybrid_metrics["mrr"] == 0.5
    assert reranked_metrics["precision_at_k"] == 1.0
    assert reranked_metrics["recall_at_k"] == 1.0
    assert reranked_metrics["ndcg_at_k"] > hybrid_metrics["ndcg_at_k"]
    assert (vector_metrics["latency_ms"], hybrid_metrics["latency_ms"], reranked_metrics["latency_ms"]) == (12, 18, 31)
