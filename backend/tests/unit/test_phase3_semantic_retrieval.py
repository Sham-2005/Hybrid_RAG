"""Semantic retrieval behavior checks using a deterministic local-vector fixture."""

import asyncio
from types import SimpleNamespace

import numpy as np

from app.retrieval.semantic_retriever import SemanticRetriever


class _Repository:
    def __init__(self):
        self.records = {
            1: SimpleNamespace(
                id=1, chunk_id="chunk-learning", document_id=8,
                document_name="ml-guide.pdf", filename="ml-guide.pdf", page_number=4,
                content="A model improves by learning patterns from training examples.",
                chunk_index=2,
            ),
            2: SimpleNamespace(
                id=2, chunk_id="chunk-garden", document_id=9,
                document_name="gardening.pdf", filename="gardening.pdf", page_number=1,
                content="Basil grows well in warm soil with regular watering.",
                chunk_index=0,
            ),
        }

    def get_chunk_ids_for_documents(self, document_ids):
        return [cid for cid, chunk in self.records.items() if chunk.document_id in document_ids]

    def get_chunks_by_ids(self, ids):
        return {cid: self.records[cid] for cid in ids if cid in self.records}


class _Model:
    # Fixture represents the encoder's semantic space: two paraphrases cluster together.
    vectors = {
        "How do computers improve from examples?": [1.0, 0.0],
        "What lets a machine get better through experience?": [1.0, 0.0],
        "machine learning": [0.98, 0.2],
        "How should I water basil plants?": [0.0, 1.0],
    }

    def encode_query(self, query):
        return np.asarray(self.vectors[query], dtype=np.float32)


class _Index:
    total_vectors = 2

    def search(self, vector, top_k, allowed_chunk_ids=None):
        candidates = [(1, [1.0, 0.0]), (2, [0.0, 1.0])]
        if allowed_chunk_ids is not None:
            candidates = [entry for entry in candidates if entry[0] in allowed_chunk_ids]
        ranked = sorted(
            ((cid, float(np.dot(vector, value))) for cid, value in candidates),
            key=lambda item: item[1], reverse=True,
        )
        return ranked[:top_k]


def test_paraphrases_and_keyword_query_retrieve_semantic_passage():
    retriever = SemanticRetriever(
        doc_repo=_Repository(), model_registry=_Model(), vector_store=_Index()
    )
    phrasings = [
        "How do computers improve from examples?",
        "What lets a machine get better through experience?",
        "machine learning",
    ]
    results = [asyncio.run(retriever.search(q, top_k=1))["results"] for q in phrasings]

    assert all(result[0]["chunk_id"] == "chunk-learning" for result in results)
    assert results[0][0]["document_name"] == "ml-guide.pdf"
    assert results[0][0]["page_number"] == 4
    assert results[0][0]["rank"] == 1
    assert 0.0 <= results[0][0]["similarity_score"] <= 1.0


def test_contextually_different_query_returns_different_passage_and_filter_works():
    retriever = SemanticRetriever(
        doc_repo=_Repository(), model_registry=_Model(), vector_store=_Index()
    )
    different = asyncio.run(
        retriever.search("How should I water basil plants?", top_k=1)
    )["results"]
    filtered = asyncio.run(
        retriever.search(
            "machine learning", top_k=5, document_ids=[9]
        )
    )["results"]

    assert different[0]["chunk_id"] == "chunk-garden"
    assert filtered and all(hit["document_id"] == 9 for hit in filtered)
