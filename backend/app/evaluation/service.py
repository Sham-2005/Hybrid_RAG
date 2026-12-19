"""Run the same judged query set through vector, keyword, hybrid, and reranked retrieval."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence
import uuid

from app.core.config import Settings
from app.db.repositories import DocumentRepository, EvaluationRepository
from app.llm.ollama_client import OllamaClient
from app.llm.prompts import build_rag_messages
from app.ml.model_registry import ModelRegistry
from app.retrieval.metrics import evaluate_ranking

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.retrieval.bm25_store import BM25Store
    from app.retrieval.hybrid_retriever import HybridRetriever, HydratedHit
    from app.retrieval.reranker import CrossEncoderReranker
    from app.retrieval.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)

EXPERIMENTS = (
    "faiss_vector",
    "bm25_keyword",
    "hybrid_rrf",
    "hybrid_reranked",
)

JUDGE_SYSTEM = """You are an evaluation judge. Use only the supplied question, answer, retrieved evidence, and optional reference answer.
Return one JSON object with numeric scores from 0.0 to 1.0:
{"faithfulness": 0.0, "answer_relevance": 0.0, "faithfulness_reason": "...", "relevance_reason": "..."}
Faithfulness is the fraction of factual answer claims directly supported by the evidence; unsupported claims lower it.
Answer relevance measures whether the answer directly and sufficiently addresses the question. A reference answer, if supplied, is guidance, not a substitute for checking evidence.
Do not treat the scores as probabilities. Do not add markdown or text outside the JSON object."""


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(valid) / len(valid) if valid else None


def summarize_run(run: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate only actual, persisted measurements; absent metrics remain null."""
    experiment_summaries = []
    by_experiment: Dict[str, Dict[str, Any]] = {}
    for experiment in EXPERIMENTS:
        selected = [row for row in rows if row["experiment"] == experiment]
        metric_rows = [row["metrics"] for row in selected if row["metrics"] is not None]
        summary = {
            "experiment": experiment,
            "query_count": int(run.get("query_count", 0)),
            "successful_query_count": len(metric_rows),
            "failed_query_count": sum(1 for row in selected if row["failure_reason"]),
            "precision_at_k": _mean([m.get("precision_at_k") for m in metric_rows]),
            "recall_at_k": _mean([m.get("recall_at_k") for m in metric_rows]),
            "mrr": _mean([m.get("mrr") for m in metric_rows]),
            "ndcg_at_k": _mean([m.get("ndcg_at_k") for m in metric_rows]),
            "average_retrieval_ms": _mean([row["retrieval_ms"] for row in selected]),
            "average_rerank_ms": _mean([row["rerank_ms"] for row in selected]),
            "average_end_to_end_ms": _mean([row["end_to_end_ms"] for row in selected]),
            "average_faithfulness": _mean([row["faithfulness_score"] for row in selected]),
            "average_answer_relevance": _mean([row["answer_relevance"] for row in selected]),
        }
        by_experiment[experiment] = summary
        experiment_summaries.append(summary)

    hybrid = by_experiment["hybrid_rrf"]
    reranked = by_experiment["hybrid_reranked"]
    improvement_fields = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")
    improvement = {
        key: (
            reranked[key] - hybrid[key]
            if reranked[key] is not None and hybrid[key] is not None
            else None
        )
        for key in improvement_fields
    }
    failures = [
        {
            "query_id": row["query_id"],
            "query_key": row["query_key"],
            "query": row["query_text"],
            "experiment": row["experiment"],
            "reason": row["failure_reason"],
        }
        for row in rows if row["failure_reason"]
    ]
    return {
        "run_id": run["run_id"],
        "status": run["status"],
        "query_count": int(run.get("query_count", 0)),
        "top_k": int(run["top_k"]),
        "candidate_count": int(run["candidate_count"]),
        "answer_evaluation": bool(run["answer_evaluation"]),
        "evaluator_model": run.get("evaluator_model"),
        "experiments": experiment_summaries,
        "reranking_improvement": improvement,
        "failed_cases": failures,
        "error_message": run.get("error_message"),
        "started_at": run.get("started_at"),
        "completed_at": run.get("completed_at"),
    }


class EvaluationService:
    def __init__(
        self,
        *,
        settings: Settings,
        eval_repo: EvaluationRepository,
        doc_repo: DocumentRepository,
        semantic_retriever: SemanticRetriever,
        bm25_store: BM25Store,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        model_registry: ModelRegistry,
        ollama_client: OllamaClient,
    ):
        self.settings = settings
        self.eval_repo = eval_repo
        self.doc_repo = doc_repo
        self.semantic_retriever = semantic_retriever
        self.bm25_store = bm25_store
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.model_registry = model_registry
        self.ollama_client = ollama_client

    @staticmethod
    def _ranking_from_hits(hits, *, rank_by_final: bool = False) -> List[Dict[str, Any]]:
        return [
            {
                "rank": int(
                    (hit.final_rank if rank_by_final else None)
                    or hit.rrf_rank or hit.vector_rank or hit.bm25_rank or i
                ),
                "chunk_id": hit.chunk_id,
                "vector_id": hit.vector_id,
                "document_id": hit.document_id,
                "document_name": hit.document_name,
                "page_number": hit.page_number,
                "content": hit.content,
                "vector_rank": hit.vector_rank,
                "vector_score": hit.vector_score,
                "bm25_rank": hit.bm25_rank,
                "bm25_score": hit.bm25_score,
                "rrf_rank": hit.rrf_rank,
                "rrf_score": hit.rrf_score,
                "original_rank": hit.original_rank,
                "new_rank": hit.final_rank,
                "rerank_score": hit.rerank_score,
            }
            for i, hit in enumerate(hits, start=1)
        ]

    def _rank_metrics(self, ranking: List[Dict[str, Any]], judgments: Dict[str, int], top_k: int):
        return evaluate_ranking(
            [str(item["chunk_id"]) for item in ranking], judgments, k=top_k
        )

    async def _keyword_search(self, query: str, top_k: int) -> tuple[List[Dict[str, Any]], int]:
        start = time.perf_counter()
        raw = await asyncio.to_thread(self.bm25_store.search, query, top_k=top_k)
        records = await asyncio.to_thread(
            self.doc_repo.get_chunks_by_ids, [chunk_id for chunk_id, _ in raw]
        )
        output = []
        for rank, (vector_id, score) in enumerate(raw, start=1):
            chunk = records.get(vector_id)
            if chunk is None:
                continue
            output.append({
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "vector_id": chunk.id,
                "document_id": chunk.document_id,
                "document_name": chunk.document_name or chunk.filename or "",
                "page_number": chunk.page_number,
                "content": chunk.content,
                "bm25_rank": rank,
                "bm25_score": float(score),
            })
        return output, int((time.perf_counter() - start) * 1000)

    async def _judge_answer(
        self, *, query: str, answer: str, evidence: Sequence[HydratedHit], expected_answer: Optional[str]
    ) -> Dict[str, Any]:
        context = "\n\n".join(
            f"[{hit.document_name}, page {hit.page_number if hit.page_number is not None else 'not given'}]\n{hit.content}"
            for hit in evidence
        )
        user_content = (
            f"QUESTION:\n{query}\n\nANSWER:\n{answer}\n\nEVIDENCE:\n{context}\n\n"
            f"OPTIONAL REFERENCE ANSWER:\n{expected_answer or '(not provided)'}"
        )
        raw = await self.ollama_client.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=256,
            top_p=0.2,
            repeat_penalty=1.0,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        result = json.loads(cleaned)
        faithfulness = float(result["faithfulness"])
        relevance = float(result["answer_relevance"])
        if not (0.0 <= faithfulness <= 1.0 and 0.0 <= relevance <= 1.0):
            raise ValueError("Judge scores must be between 0 and 1.")
        return {
            "faithfulness_score": faithfulness,
            "answer_relevance": relevance,
            "judge_details": {
                "faithfulness_reason": str(result.get("faithfulness_reason", "")),
                "relevance_reason": str(result.get("relevance_reason", "")),
                "evaluator_model": self.ollama_client.model,
                "score_type": "local_llm_judge_estimate",
            },
        }

    async def run(self, run_id: str) -> None:
        run = self.eval_repo.get_run(run_id)
        if not run:
            return
        self.eval_repo.update_run(run_id, status="running")
        dataset = self.eval_repo.list_run_queries(run_id)
        summary = self.eval_repo.get_dataset_summary()
        if not summary["ready"]:
            self.eval_repo.update_run(
                run_id,
                status="failed",
                error_message="Evaluation requires at least 100 currently judged queries with live chunk IDs.",
            )
            return

        run_errors = 0
        answer_eval_available = bool(run["answer_evaluation"])
        answer_eval_error = None
        if answer_eval_available:
            try:
                await self.ollama_client.ensure_ready()
            except Exception as exc:
                answer_eval_error = str(exc)
                logger.warning("Answer evaluation unavailable for run %s: %s", run_id, exc)

        for query_item in dataset:
            query = query_item["query_text"]
            judgments = {item["chunk_uuid"]: int(item["relevance"]) for item in query_item["judgments"]}
            try:
                vector_result = await self.semantic_retriever.search(query, top_k=run["candidate_count"])
                vector_ranking = [
                    {
                        "rank": int(hit["rank"]),
                        "chunk_id": hit["chunk_id"],
                        "document_id": hit["document_id"],
                        "document_name": hit["document_name"],
                        "page_number": hit["page_number"],
                        "content": hit["chunk_content"],
                        "vector_rank": int(hit["rank"]),
                        "vector_score": float(hit["similarity_score"]),
                    }
                    for hit in vector_result["results"]
                ]
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="faiss_vector",
                    ranking=vector_ranking,
                    metrics=self._rank_metrics(vector_ranking, judgments, run["top_k"]),
                    retrieval_ms=vector_result["search_ms"],
                )
            except Exception as exc:
                run_errors += 1
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="faiss_vector",
                    failure_reason=str(exc),
                )

            try:
                bm25_ranking, bm25_ms = await self._keyword_search(query, run["candidate_count"])
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="bm25_keyword",
                    ranking=bm25_ranking,
                    metrics=self._rank_metrics(bm25_ranking, judgments, run["top_k"]),
                    retrieval_ms=bm25_ms,
                )
            except Exception as exc:
                run_errors += 1
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="bm25_keyword",
                    failure_reason=str(exc),
                )

            hybrid_started = time.perf_counter()
            hybrid = None
            try:
                hybrid = await self.hybrid_retriever.retrieve(
                    query,
                    vector_k=run["candidate_count"],
                    bm25_k=run["candidate_count"],
                    rrf_k=self.settings.rrf_k,
                    rrf_top_k=run["candidate_count"],
                )
                hybrid_ranking = self._ranking_from_hits(hybrid.rrf_hits)
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="hybrid_rrf",
                    ranking=hybrid_ranking,
                    metrics=self._rank_metrics(hybrid_ranking, judgments, run["top_k"]),
                    retrieval_ms=hybrid.retrieval_ms,
                )
            except Exception as exc:
                run_errors += 1
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="hybrid_rrf",
                    failure_reason=str(exc),
                )

            if hybrid is None:
                run_errors += 1
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="hybrid_reranked",
                    failure_reason="Hybrid retrieval failed; reranking was not run.",
                )
                continue

            try:
                original_order, selected, rerank_ms = await self.reranker.rerank_with_details(
                    query, hybrid.rrf_hits, top_n=run["top_k"]
                )
                reranked_all = sorted(
                    original_order,
                    key=lambda hit: hit.final_rank if hit.final_rank is not None else 10**9,
                )
                reranked_ranking = self._ranking_from_hits(reranked_all, rank_by_final=True)
                end_to_end_ms = None
                generation_ms = None
                answer = None
                faithfulness = None
                answer_relevance = None
                judge_details = None
                answer_failure = answer_eval_error

                if answer_eval_available and answer_eval_error is None:
                    try:
                        messages = build_rag_messages(query=query, chunks=selected)
                        generation_start = time.perf_counter()
                        answer = await self.ollama_client.chat(
                            messages,
                            temperature=self.settings.llm_temperature,
                            max_tokens=self.settings.llm_max_tokens,
                            top_p=self.settings.llm_top_p,
                            repeat_penalty=self.settings.llm_repeat_penalty,
                        )
                        generation_ms = int((time.perf_counter() - generation_start) * 1000)
                        end_to_end_ms = int((time.perf_counter() - hybrid_started) * 1000)
                        judged = await self._judge_answer(
                            query=query,
                            answer=answer,
                            evidence=selected,
                            expected_answer=query_item.get("expected_answer"),
                        )
                        faithfulness = judged["faithfulness_score"]
                        answer_relevance = judged["answer_relevance"]
                        judge_details = judged["judge_details"]
                    except Exception as exc:
                        answer_failure = f"Answer generation/judging unavailable: {exc}"
                        logger.warning("Answer evaluation failed for query %s: %s", query_item["query_key"], exc)

                self.eval_repo.add_run_result(
                    run_id=run_id,
                    query_id=query_item["id"],
                    experiment="hybrid_reranked",
                    ranking=reranked_ranking,
                    metrics=self._rank_metrics(reranked_ranking, judgments, run["top_k"]),
                    retrieval_ms=hybrid.retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=generation_ms,
                    end_to_end_ms=end_to_end_ms,
                    answer_text=answer,
                    faithfulness_score=faithfulness,
                    answer_relevance=answer_relevance,
                    judge_details=judge_details,
                    failure_reason=answer_failure,
                )
                if answer_failure:
                    run_errors += 1
            except Exception as exc:
                run_errors += 1
                self.eval_repo.add_run_result(
                    run_id=run_id, query_id=query_item["id"], experiment="hybrid_reranked",
                    retrieval_ms=hybrid.retrieval_ms, failure_reason=str(exc),
                )

        final_status = "completed_with_errors" if run_errors else "completed"
        self.eval_repo.update_run(run_id, status=final_status)

    def get_run_response(self, run_id: str) -> Optional[Dict[str, Any]]:
        run = self.eval_repo.get_run(run_id)
        if not run:
            return None
        rows = self.eval_repo.get_run_results(run_id)
        return {
            **summarize_run(run, rows),
            "results": rows,
        }
