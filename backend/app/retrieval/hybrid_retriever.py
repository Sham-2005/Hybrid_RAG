"""Parallel sparse and dense retrieval with Reciprocal Rank Fusion."""

import asyncio
from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

from app.db.models import ChunkRecord
from app.db.repositories import DocumentRepository
from app.retrieval.bm25_store import BM25Store
from app.retrieval.fusion import FusedHit, reciprocal_rank_fusion

if TYPE_CHECKING:
    from app.ml.model_registry import ModelRegistry
    from app.retrieval.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HydratedHit:
    chunk_id: str
    vector_id: int
    document_id: int
    document_name: str
    filename: str
    content: str
    page_number: Optional[int]
    section_label: Optional[str]
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rrf_rank: Optional[int] = None
    original_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    final_rank: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "vector_id": self.vector_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "filename": self.filename,
            "content": self.content,
            "page_number": self.page_number,
            "section_label": self.section_label,
            "vector_score": self.vector_score,
            "vector_rank": self.vector_rank,
            "bm25_score": self.bm25_score,
            "bm25_rank": self.bm25_rank,
            "rrf_score": self.rrf_score,
            "rrf_rank": self.rrf_rank,
            "original_rank": self.original_rank,
            "rerank_score": self.rerank_score,
            "final_rank": self.final_rank,
        }


@dataclass(slots=True)
class HybridSearchOutput:
    vector_hits: List[HydratedHit]
    bm25_hits: List[HydratedHit]
    rrf_hits: List[HydratedHit]
    retrieval_ms: int


def _make_hit(chunk: ChunkRecord, vector_id: int) -> HydratedHit:
    filename = chunk.filename or f"document_{chunk.document_id}"
    return HydratedHit(
        chunk_id=chunk.chunk_id,
        vector_id=vector_id,
        document_id=chunk.document_id,
        document_name=chunk.document_name or filename,
        filename=filename,
        content=chunk.content,
        page_number=chunk.page_number,
        section_label=chunk.section_label,
    )


def _hydrate_raw_hits(
    raw_hits: Sequence[Tuple[int, float]],
    chunk_map: Dict[int, ChunkRecord],
    *,
    source: str,
) -> List[HydratedHit]:
    hydrated = []
    for rank, (vector_id, score) in enumerate(raw_hits, start=1):
        chunk = chunk_map.get(vector_id)
        if chunk is None:
            continue
        item = _make_hit(chunk, vector_id)
        if source == "vector":
            item.vector_score, item.vector_rank = float(score), rank
        else:
            item.bm25_score, item.bm25_rank = float(score), rank
        hydrated.append(item)
    return hydrated


def _hydrate_fused_hits(
    fused_hits: Sequence[FusedHit], chunk_map: Dict[int, ChunkRecord]
) -> List[HydratedHit]:
    hydrated = []
    for hit in fused_hits:
        chunk = chunk_map.get(hit.chunk_id)
        if chunk is None:
            continue
        item = _make_hit(chunk, hit.chunk_id)
        item.vector_score, item.vector_rank = hit.vector_score, hit.vector_rank
        item.bm25_score, item.bm25_rank = hit.bm25_score, hit.bm25_rank
        item.rrf_score, item.rrf_rank = hit.rrf_score, hit.rrf_rank
        hydrated.append(item)
    return hydrated


class HybridRetriever:
    """Execute FAISS and BM25 concurrently, then merge their ranks with RRF."""

    def __init__(self, *, doc_repo: DocumentRepository, model_registry: "ModelRegistry",
                 vector_store: "FaissVectorStore", bm25_store: BM25Store):
        self.doc_repo = doc_repo
        self.model_registry = model_registry
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    async def retrieve(
        self,
        query: str,
        *,
        document_ids: Optional[List[int]] = None,
        vector_k: int = 20,
        bm25_k: int = 20,
        rrf_k: int = 60,
        rrf_top_k: int = 20,
    ) -> HybridSearchOutput:
        started = time.perf_counter()
        allowed_ids: Optional[Set[int]] = None
        if document_ids:
            allowed_ids = set(await asyncio.to_thread(
                self.doc_repo.get_chunk_ids_for_documents, document_ids
            ))
            if not allowed_ids:
                return HybridSearchOutput([], [], [], int((time.perf_counter() - started) * 1000))

        def dense_search():
            if self.vector_store.total_vectors == 0:
                return []
            return self.vector_store.search(
                self.model_registry.encode_query(query),
                top_k=vector_k,
                allowed_chunk_ids=allowed_ids,
            )

        async def safe_call(label, call):
            try:
                return await asyncio.to_thread(call)
            except Exception:
                logger.exception("%s retrieval failed; continuing with the other retriever.", label)
                return []

        raw_vector_hits, raw_bm25_hits = await asyncio.gather(
            safe_call("FAISS", dense_search),
            safe_call("BM25", lambda: self.bm25_store.search(
                query, top_k=bm25_k, allowed_chunk_ids=allowed_ids
            )),
        )
        fused = reciprocal_rank_fusion(
            raw_vector_hits, raw_bm25_hits, rrf_k=rrf_k, top_k=rrf_top_k
        )
        all_ids = (
            {cid for cid, _ in raw_vector_hits}
            | {cid for cid, _ in raw_bm25_hits}
            | {hit.chunk_id for hit in fused}
        )
        chunk_map = await asyncio.to_thread(self.doc_repo.get_chunks_by_ids, all_ids)
        return HybridSearchOutput(
            vector_hits=_hydrate_raw_hits(raw_vector_hits, chunk_map, source="vector"),
            bm25_hits=_hydrate_raw_hits(raw_bm25_hits, chunk_map, source="bm25"),
            rrf_hits=_hydrate_fused_hits(fused, chunk_map),
            retrieval_ms=int((time.perf_counter() - started) * 1000),
        )
