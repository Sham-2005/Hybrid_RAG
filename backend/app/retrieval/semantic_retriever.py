"""Local Sentence Transformers query encoding and FAISS semantic retrieval."""

import asyncio
import time
from typing import TYPE_CHECKING, List, Optional

from app.db.repositories import DocumentRepository
if TYPE_CHECKING:
    from app.ml.model_registry import ModelRegistry
    from app.retrieval.vector_store import FaissVectorStore


class SemanticRetriever:
    def __init__(
        self,
        *,
        doc_repo: DocumentRepository,
        model_registry: "ModelRegistry",
        vector_store: "FaissVectorStore",
    ):
        self.doc_repo = doc_repo
        self.model_registry = model_registry
        self.vector_store = vector_store

    def _search_sync(
        self, query: str, *, top_k: int, document_ids: Optional[List[int]] = None
    ) -> dict:
        started = time.perf_counter()
        allowed_ids = None
        if document_ids:
            allowed_ids = set(self.doc_repo.get_chunk_ids_for_documents(document_ids))
            if not allowed_ids:
                return {"results": [], "search_ms": int((time.perf_counter() - started) * 1000)}

        if self.vector_store.total_vectors == 0:
            return {"results": [], "search_ms": int((time.perf_counter() - started) * 1000)}

        query_vector = self.model_registry.encode_query(query)
        raw_hits = self.vector_store.search(
            query_vector, top_k=top_k, allowed_chunk_ids=allowed_ids
        )
        records = self.doc_repo.get_chunks_by_ids([chunk_id for chunk_id, _ in raw_hits])
        results = []
        for rank, (vector_id, score) in enumerate(raw_hits, start=1):
            chunk = records.get(vector_id)
            if chunk is None:
                continue  # stale index entry; next startup reconciliation removes it
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name or chunk.filename or "",
                    "page_number": chunk.page_number,
                    "chunk_content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                    "similarity_score": float(score),
                    "rank": rank,
                }
            )
        return {"results": results, "search_ms": int((time.perf_counter() - started) * 1000)}

    async def search(
        self, query: str, *, top_k: int = 10, document_ids: Optional[List[int]] = None
    ) -> dict:
        return await asyncio.to_thread(
            self._search_sync, query, top_k=top_k, document_ids=document_ids
        )
