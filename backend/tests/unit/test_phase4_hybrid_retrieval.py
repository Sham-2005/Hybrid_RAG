"""BM25, FAISS-list, and RRF comparison tests without model downloads."""

import asyncio
from types import SimpleNamespace

import pytest

from app.retrieval.bm25_store import BM25Store
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid_retriever import HybridRetriever


def test_bm25_index_updates_and_keyword_ranking(tmp_path):
    store = BM25Store(tmp_path / "bm25.json")
    store.reset_from_chunks([
        (11, "Random Forest combines many decision trees."),
        (12, "A forest has trees and wildlife."),
        (13, "Neural networks learn from examples."),
    ])

    hits = store.search("random forest", top_k=5)
    assert hits and hits[0][0] == 11
    assert hits[0][1] > 0
    assert all(chunk_id != 13 for chunk_id, _ in hits)

    store.remove_ids([11])
    assert [chunk_id for chunk_id, _ in store.search("random forest", top_k=5)] == [12]
    assert store.total_documents == 2
    reloaded = BM25Store(tmp_path / "bm25.json")
    assert reloaded.total_documents == 2
    assert reloaded.search("forest", top_k=1)[0][0] == 12


class _Repo:
    def __init__(self):
        self.chunks = {
            11: SimpleNamespace(id=11, chunk_id="rf-keyword", document_id=2,
                document_name="trees.pdf", filename="trees.pdf", content="Random Forest combines many decision trees.",
                page_number=3, section_label="Models"),
            12: SimpleNamespace(id=12, chunk_id="rf-concept", document_id=3,
                document_name="ensembles.pdf", filename="ensembles.pdf", content="An ensemble averages predictions from many independent trees.",
                page_number=7, section_label="Ensembles"),
            13: SimpleNamespace(id=13, chunk_id="garden", document_id=4,
                document_name="garden.pdf", filename="garden.pdf", content="Plant tomatoes in rich soil.",
                page_number=1, section_label=None),
        }

    def get_chunks_by_ids(self, ids):
        return {cid: self.chunks[cid] for cid in ids if cid in self.chunks}

    def get_chunk_ids_for_documents(self, document_ids):
        return [cid for cid, chunk in self.chunks.items() if chunk.document_id in document_ids]


class _Dense:
    total_vectors = 2

    def search(self, query, *, top_k, allowed_chunk_ids=None):
        hits = [(12, 0.91), (11, 0.78)]
        if allowed_chunk_ids is not None:
            hits = [hit for hit in hits if hit[0] in allowed_chunk_ids]
        return hits[:top_k]


class _Model:
    def encode_query(self, query):
        return [1.0, 0.0]


class _Keyword:
    def search(self, query, *, top_k, allowed_chunk_ids=None):
        hits = [(11, 4.2)]
        if allowed_chunk_ids is not None:
            hits = [hit for hit in hits if hit[0] in allowed_chunk_ids]
        return hits[:top_k]


def test_bm25_faiss_only_and_combined_results_keep_ranks():
    retriever = HybridRetriever(
        doc_repo=_Repo(), model_registry=_Model(), vector_store=_Dense(), bm25_store=_Keyword()
    )
    output = asyncio.run(retriever.retrieve("Explain Random Forest", vector_k=2, bm25_k=2, rrf_top_k=5))

    assert [hit.chunk_id for hit in output.bm25_hits] == ["rf-keyword"]
    assert [hit.chunk_id for hit in output.vector_hits] == ["rf-concept", "rf-keyword"]
    assert output.rrf_hits[0].chunk_id == "rf-keyword"
    assert output.rrf_hits[0].bm25_rank == 1 and output.rrf_hits[0].vector_rank == 2
    assert all(hit.document_name and hit.page_number is not None for hit in output.rrf_hits)


def test_missing_dense_results_do_not_break_keyword_retrieval():
    class BrokenDense(_Dense):
        def search(self, *args, **kwargs):
            raise RuntimeError("FAISS unavailable")

    retriever = HybridRetriever(
        doc_repo=_Repo(), model_registry=_Model(), vector_store=BrokenDense(), bm25_store=_Keyword()
    )
    output = asyncio.run(retriever.retrieve("Random Forest", vector_k=2, bm25_k=2))
    assert output.vector_hits == []
    assert [hit.chunk_id for hit in output.bm25_hits] == ["rf-keyword"]
    assert output.rrf_hits[0].rrf_rank == 1


def test_missing_keyword_results_do_not_break_dense_retrieval():
    class BrokenKeyword:
        def search(self, *args, **kwargs):
            raise RuntimeError("BM25 unavailable")

    retriever = HybridRetriever(
        doc_repo=_Repo(), model_registry=_Model(), vector_store=_Dense(), bm25_store=BrokenKeyword()
    )
    output = asyncio.run(retriever.retrieve("Random Forest", vector_k=2, bm25_k=2))
    assert output.bm25_hits == []
    assert [hit.chunk_id for hit in output.vector_hits] == ["rf-concept", "rf-keyword"]
    assert output.rrf_hits[0].rrf_rank == 1


def test_rrf_deduplicates_chunks_and_uses_rank_reciprocals():
    fused = reciprocal_rank_fusion([(1, 0.8), (2, 0.7)], [(2, 4.0), (3, 3.0)], rrf_k=60, top_k=10)
    by_id = {hit.chunk_id: hit for hit in fused}
    assert len(fused) == 3
    assert by_id[2].vector_rank == 2 and by_id[2].bm25_rank == 1
    assert by_id[2].rrf_score == pytest.approx(1 / 62 + 1 / 61)
