"""Local BGE cross-encoder scoring for hybrid retrieval candidates."""

import asyncio
from copy import copy
import logging
import math
import time
from typing import List, Optional, Tuple

from app.core.exceptions import RerankerError
from app.retrieval.hybrid_retriever import HydratedHit

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Score query-passage pairs with a cached local CrossEncoder model."""

    def __init__(self, model_registry, *, batch_size: int = 16):
        self.model_registry = model_registry
        self.batch_size = batch_size

    def _score_candidates(
        self, query: str, candidates: List[HydratedHit]
    ) -> Tuple[List[HydratedHit], int]:
        started = time.perf_counter()
        if not candidates:
            return [], 0
        try:
            scores: List[float] = []
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start : start + self.batch_size]
                scores.extend(self.model_registry.score_pairs(
                    query,
                    [item.content for item in batch],
                    batch_size=self.batch_size,
                ))
            if len(scores) != len(candidates) or not all(math.isfinite(float(s)) for s in scores):
                raise ValueError("Cross-encoder returned invalid relevance scores.")
        except Exception as exc:
            logger.exception("BGE reranker inference failed: %s", exc)
            raise RerankerError(f"Cross-encoder reranking failed: {exc}") from exc

        rescored: List[HydratedHit] = []
        for candidate, score in zip(candidates, scores):
            updated = copy(candidate)
            updated.original_rank = candidate.rrf_rank
            updated.rerank_score = float(score)
            rescored.append(updated)
        rescored.sort(
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -math.inf),
                item.original_rank if item.original_rank is not None else math.inf,
            )
        )
        for rank, item in enumerate(rescored, start=1):
            item.final_rank = rank
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return rescored, elapsed_ms

    async def rerank_with_details(
        self, query: str, candidates: List[HydratedHit], *, top_n: int = 5
    ) -> Tuple[List[HydratedHit], List[HydratedHit], int]:
        """Return candidates in original order with scores, final top-N, and latency."""
        if top_n <= 0:
            raise ValueError("top_n must be positive")
        rescored, elapsed_ms = await asyncio.to_thread(self._score_candidates, query, candidates)
        original_order = sorted(
            rescored,
            key=lambda item: item.original_rank if item.original_rank is not None else math.inf,
        )
        return original_order, rescored[:top_n], elapsed_ms

    async def rerank(
        self,
        query: str,
        candidates: List[HydratedHit],
        *,
        top_n: int = 5,
        min_score: Optional[float] = None,
    ) -> Tuple[List[HydratedHit], int]:
        """Compatibility wrapper returning only selected hits and inference latency."""
        original, _, elapsed_ms = await self.rerank_with_details(query, candidates, top_n=top_n)
        ranked = sorted(
            original,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -math.inf),
                item.original_rank if item.original_rank is not None else math.inf,
            ),
        )
        if min_score is not None:
            ranked = [hit for hit in ranked if (hit.rerank_score or 0.0) >= min_score]
        ranked = ranked[:top_n]
        for rank, hit in enumerate(ranked, start=1):
            hit.final_rank = rank
        return ranked, elapsed_ms
