"""Reciprocal Rank Fusion (RRF) for combining dense and sparse retrieval lists."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(slots=True)
class FusedHit:
    chunk_id: int
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rrf_score: float = 0.0
    rrf_rank: int = 0


def reciprocal_rank_fusion(
    vector_hits: Sequence[Tuple[int, float]],
    bm25_hits: Sequence[Tuple[int, float]],
    *,
    rrf_k: int = 60,
    top_k: int = 15,
) -> List[FusedHit]:
    """Merge ranked dense and sparse hits using Reciprocal Rank Fusion."""
    merged: Dict[int, FusedHit] = {}

    for rank_idx, (chunk_id, score) in enumerate(vector_hits, start=1):
        entry = merged.setdefault(chunk_id, FusedHit(chunk_id=chunk_id))
        entry.vector_score = float(score)
        entry.vector_rank = rank_idx
        entry.rrf_score += 1.0 / (rrf_k + rank_idx)

    for rank_idx, (chunk_id, score) in enumerate(bm25_hits, start=1):
        entry = merged.setdefault(chunk_id, FusedHit(chunk_id=chunk_id))
        entry.bm25_score = float(score)
        entry.bm25_rank = rank_idx
        entry.rrf_score += 1.0 / (rrf_k + rank_idx)

    ranked = sorted(
        merged.values(),
        key=lambda item: (
            -item.rrf_score,
            -(item.vector_score if item.vector_score is not None else -1.0),
            -(item.bm25_score if item.bm25_score is not None else -1.0),
            item.chunk_id,
        ),
    )

    for rank_idx, item in enumerate(ranked[:top_k], start=1):
        item.rrf_rank = rank_idx

    return ranked[:top_k]
