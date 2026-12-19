"""Human-judged dataset management and reproducible evaluation runs."""

import csv
import io
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile
from fastapi.responses import StreamingResponse

from app.api.deps import AppContainer, get_container
from app.core.exceptions import ValidationError
from app.evaluation.service import EXPERIMENTS
from pydantic import BaseModel, Field

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


class EvaluationRunRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=100)
    candidate_count: int = Field(default=20, ge=1, le=500)
    answer_evaluation: bool = True


@router.get("/dashboard")
async def dashboard(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    repo = container.evaluation_repository
    dataset = repo.get_dataset_summary()
    runs = repo.list_runs(limit=10)
    latest = container.evaluation_service.get_run_response(runs[0]["run_id"]) if runs else None
    return {"dataset": dataset, "latest_run": latest, "recent_runs": runs}


@router.get("/dataset/template.csv")
async def dataset_template():
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow([
        "query_id", "query", "relevant_chunk_id", "relevance",
        "judgment_rationale", "expected_answer", "query_rationale",
    ])
    writer.writerow(["# Add 100+ human-judged queries; relevance is graded 0–3; use stable chunk UUIDs."])
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=retrievo-evaluation-template.csv"},
    )


@router.post("/dataset/import")
async def import_dataset(
    file: UploadFile = File(...), container: AppContainer = Depends(get_container)
) -> dict[str, int]:
    if not (file.filename or "").lower().endswith(".csv"):
        raise ValidationError("Upload a CSV file with human relevance judgments.")
    try:
        raw = await file.read(container.settings.max_upload_size_bytes + 1)
        if len(raw) > container.settings.max_upload_size_bytes:
            raise ValueError("Evaluation CSV exceeds the configured upload size limit.")
        decoded = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded))
        required = {"query_id", "query", "relevant_chunk_id", "relevance"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError("CSV must include query_id, query, relevant_chunk_id, and relevance columns.")
        rows = [row for row in reader if row.get("query_id", "").strip() and not row["query_id"].startswith("#")]
        return container.evaluation_repository.import_judgments(rows)
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        raise ValidationError(str(exc)) from exc


@router.post("/runs", status_code=202)
async def start_run(
    payload: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if payload.candidate_count < payload.top_k:
        raise ValidationError("candidate_count must be greater than or equal to top_k.")
    if payload.candidate_count > container.settings.reranker_candidate_limit:
        raise ValidationError(
            f"candidate_count cannot exceed {container.settings.reranker_candidate_limit}."
        )
    dataset = container.evaluation_repository.get_dataset_summary()
    if not dataset["ready"]:
        raise ValidationError(
            f"Import at least 100 human-judged queries with current chunk IDs first; "
            f"{dataset['judged_query_count']} of {dataset['minimum_queries']} are ready."
        )
    run_id = f"eval_{uuid.uuid4().hex}"
    container.evaluation_repository.create_run(
        run_id=run_id,
        top_k=payload.top_k,
        candidate_count=payload.candidate_count,
        answer_evaluation=payload.answer_evaluation,
        evaluator_model=container.settings.ollama_model if payload.answer_evaluation else "disabled",
        config={"experiments": list(EXPERIMENTS), "rrf_k": container.settings.rrf_k},
    )
    background_tasks.add_task(container.evaluation_service.run, run_id)
    return {"run_id": run_id, "status": "queued", "query_count": dataset["query_count"]}


@router.get("/runs/{run_id}")
async def get_run(run_id: str, container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    result = container.evaluation_service.get_run_response(run_id)
    if result is None:
        raise ValidationError(f"Evaluation run {run_id} was not found.", status_code=404)
    return result


@router.get("/runs/{run_id}/export.csv")
async def export_run(run_id: str, container: AppContainer = Depends(get_container)):
    run = container.evaluation_repository.get_run(run_id)
    if not run:
        raise ValidationError(f"Evaluation run {run_id} was not found.", status_code=404)
    results = container.evaluation_repository.get_run_results(run_id)
    judgments_by_query = {
        item["query_id"]: {label["chunk_uuid"]: label["relevance"] for label in item["judgments"]}
        for item in container.evaluation_repository.list_run_queries(run_id)
    }
    output = io.StringIO(newline="")
    fields = [
        "run_id", "query_id", "query_key", "query", "experiment", "retrieval_ms",
        "rerank_ms", "generation_ms", "end_to_end_ms", "precision_at_k", "recall_at_k",
        "mrr", "ndcg_at_k", "faithfulness", "answer_relevance", "answer", "failure_reason",
        "rank", "chunk_id", "document_name", "page_number", "score", "relevance_label",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for result in results:
        metrics = result["metrics"] or {}
        ranking = result["ranking"] or [None]
        for hit in ranking:
            hit = hit or {}
            writer.writerow({
                "run_id": run_id, "query_id": result["query_id"], "query_key": result["query_key"],
                "query": result["query_text"], "experiment": result["experiment"],
                "retrieval_ms": result["retrieval_ms"], "rerank_ms": result["rerank_ms"],
                "generation_ms": result["generation_ms"], "end_to_end_ms": result["end_to_end_ms"],
                "precision_at_k": metrics.get("precision_at_k"), "recall_at_k": metrics.get("recall_at_k"),
                "mrr": metrics.get("mrr"), "ndcg_at_k": metrics.get("ndcg_at_k"),
                "faithfulness": result["faithfulness_score"], "answer_relevance": result["answer_relevance"],
                "answer": result["answer_text"], "failure_reason": result["failure_reason"],
                "rank": hit.get("rank"), "chunk_id": hit.get("chunk_id"),
                "document_name": hit.get("document_name"), "page_number": hit.get("page_number"),
                "score": next((hit.get(key) for key in ("rerank_score", "rrf_score", "vector_score", "bm25_score") if hit.get(key) is not None), None),
                "relevance_label": judgments_by_query.get(result["query_id"], {}).get(hit.get("chunk_id")),
            })
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={run_id}-results.csv"},
    )
