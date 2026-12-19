"""Evaluation math and label ingestion tests; fixtures are not benchmark results."""

from app.db.database import Database
from app.db.repositories import EvaluationRepository
from app.retrieval.metrics import evaluate_ranking
from app.evaluation.service import summarize_run


def test_graded_ranking_metrics_use_actual_ids():
    metrics = evaluate_ranking(
        ["marginal", "best", "irrelevant"],
        {"best": 3, "marginal": 1, "other": 2},
        k=2,
    )
    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 2 / 3
    assert metrics["mrr"] == 1.0
    assert 0 < metrics["ndcg_at_k"] < 1


def test_import_labels_validates_live_chunk_ids_and_counts_rows(tmp_path):
    db = Database(tmp_path / "eval.sqlite3")
    db.init_schema()
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents (uuid, filename, stored_path, file_type, mime_type,
               file_size_bytes, sha256_hash) VALUES ('doc-uuid', 'source.pdf', 'source.pdf',
               'pdf', 'application/pdf', 1, 'hash')"""
        )
        doc_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.executemany(
            """INSERT INTO chunks (chunk_id, document_id, document_name, chunk_index, content)
               VALUES (?, ?, 'source.pdf', ?, 'content')""",
            [("chunk-a", doc_id, 0), ("chunk-b", doc_id, 1)],
        )

    repo = EvaluationRepository(db)
    result = repo.import_judgments([
        {"query_id": "q1", "query": "Question one", "relevant_chunk_id": "chunk-a", "relevance": "3"},
        {"query_id": "q1", "query": "Question one", "relevant_chunk_id": "chunk-b", "relevance": "1"},
        {"query_id": "q2", "query": "Question two", "relevant_chunk_id": "chunk-b", "relevance": "2"},
    ])
    assert result == {"queries_imported": 2, "judgments_imported": 3}
    assert repo.get_dataset_summary()["judgment_count"] == 3
    assert not repo.get_dataset_summary()["ready"]
    repo.create_run(
        run_id="run-snapshot", top_k=5, candidate_count=10,
        answer_evaluation=False, evaluator_model="disabled", config={},
    )
    assert len(repo.list_run_queries("run-snapshot")) == 2
    assert len(repo.list_run_queries("run-snapshot")[0]["judgments"]) in (1, 2)

    try:
        repo.import_judgments([
            {"query_id": "q3", "query": "Question three", "relevant_chunk_id": "deleted", "relevance": "1"},
        ])
    except ValueError as exc:
        assert "not present" in str(exc)
    else:
        raise AssertionError("Stale chunk reference was accepted")


def test_run_summary_does_not_fill_missing_metrics_with_zero():
    run = {
        "run_id": "eval-test", "status": "completed", "query_count": 1,
        "top_k": 5, "candidate_count": 10, "answer_evaluation": 0,
    }
    result = summarize_run(run, [])
    assert result["experiments"][0]["precision_at_k"] is None
    assert result["reranking_improvement"]["ndcg_at_k"] is None
