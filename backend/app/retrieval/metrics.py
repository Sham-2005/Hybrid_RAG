"""Small ranking metrics used to evaluate retrieval and reranking fixtures."""

import math
from typing import Dict, Sequence


def evaluate_ranking(
    ranked_ids: Sequence[str],
    relevance: Dict[str, float],
    *,
    k: int,
    latency_ms: float = 0.0,
) -> dict:
    """Return Precision@K, Recall@K, MRR, NDCG@K, and supplied latency."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_ids = list(ranked_ids[:k])
    relevant_count = sum(1 for score in relevance.values() if score > 0)
    relevant_hits = sum(1 for item in top_ids if relevance.get(item, 0) > 0)
    precision = relevant_hits / k
    recall = relevant_hits / relevant_count if relevant_count else 0.0
    reciprocal_rank = next(
        (1.0 / rank for rank, item in enumerate(ranked_ids, start=1) if relevance.get(item, 0) > 0),
        0.0,
    )

    dcg = sum(
        (2 ** max(0.0, relevance.get(item, 0.0)) - 1.0) / math.log2(rank + 1)
        for rank, item in enumerate(top_ids, start=1)
    )
    ideal_scores = sorted((max(0.0, value) for value in relevance.values()), reverse=True)[:k]
    ideal_dcg = sum(
        (2 ** score - 1.0) / math.log2(rank + 1)
        for rank, score in enumerate(ideal_scores, start=1)
    )
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": reciprocal_rank,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else 0.0,
        "latency_ms": float(latency_ms),
    }
