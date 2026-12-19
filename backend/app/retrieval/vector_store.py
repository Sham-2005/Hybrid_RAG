"""FAISS dense vector store using IndexIDMap2(IndexFlatIP) keyed by SQLite chunk IDs."""

import logging
import os
from pathlib import Path
import threading
from typing import List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FaissVectorStore:
    """Thread-safe persistent FAISS index supporting incremental additions and ID-based deletion."""

    def __init__(self, index_path: Path, dimension: int = 384):
        self.index_path = index_path
        self.dimension = dimension
        self._lock = threading.RLock()
        self._index: faiss.Index = self._load_or_create()

    def _new_empty_index(self) -> faiss.Index:
        base = faiss.IndexFlatIP(self.dimension)
        return faiss.IndexIDMap2(base)

    def _load_or_create(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                loaded = faiss.read_index(str(self.index_path))
                if (
                    loaded.d == self.dimension
                    and isinstance(loaded, faiss.IndexIDMap2)
                    and loaded.metric_type == faiss.METRIC_INNER_PRODUCT
                ):
                    logger.info("Loaded FAISS index from %s (%d vectors).", self.index_path, loaded.ntotal)
                    return loaded
                logger.warning(
                    "FAISS index type, metric, or dimension mismatch; creating a fresh index.",
                )
            except Exception as exc:
                logger.warning("Failed to load FAISS index (%s); creating fresh index.", exc)
        return self._new_empty_index()

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".index.tmp")
        faiss.write_index(self._index, str(tmp_path))
        os.replace(tmp_path, self.index_path)

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return int(self._index.ntotal)

    def add_vectors(self, chunk_ids: Sequence[int], vectors: np.ndarray) -> None:
        """Add normalized vectors keyed by SQLite chunk_ids."""
        if not chunk_ids:
            return
        ids_arr = np.asarray(chunk_ids, dtype=np.int64)
        vecs_arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if vecs_arr.ndim != 2 or vecs_arr.shape[0] != len(ids_arr):
            raise ValueError("Vectors shape must match chunk_ids length.")
        if vecs_arr.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension must be {self.dimension}, got {vecs_arr.shape[1]}.")
        if len(set(ids_arr.tolist())) != len(ids_arr):
            raise ValueError("FAISS vector IDs must be unique within a batch.")
        if not np.all(np.isfinite(vecs_arr)):
            raise ValueError("Vectors must contain only finite values.")
        norms = np.linalg.norm(vecs_arr, axis=1)
        if np.any(norms == 0):
            raise ValueError("Zero vectors cannot be added to the semantic index.")
        # Inner product ranks like cosine similarity only for unit-length vectors.
        vecs_arr = np.ascontiguousarray(vecs_arr / norms[:, None], dtype=np.float32)

        with self._lock:
            self._index.remove_ids(ids_arr)
            self._index.add_with_ids(vecs_arr, ids_arr)
            self._save()

    def remove_ids(self, chunk_ids: Sequence[int]) -> int:
        """Remove vectors by SQLite chunk_id and persist."""
        if not chunk_ids:
            return 0
        ids_arr = np.asarray(list(chunk_ids), dtype=np.int64)
        with self._lock:
            removed = int(self._index.remove_ids(ids_arr))
            self._save()
            return removed

    def reset(self) -> None:
        """Reset index to empty state."""
        with self._lock:
            self._index = self._new_empty_index()
            self._save()

    def rebuild_from_chunks(self, chunks: Sequence[object]) -> None:
        """Reconcile FAISS against SQLite, the canonical source of persisted vectors."""
        ids: List[int] = []
        vectors: List[np.ndarray] = []
        for chunk in chunks:
            blob = getattr(chunk, "embedding_blob", None)
            dim = getattr(chunk, "embedding_dim", None)
            if not blob or dim != self.dimension:
                logger.warning("Skipping chunk with missing or incompatible embedding during index recovery.")
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.size != self.dimension or not np.all(np.isfinite(vector)):
                logger.warning("Skipping malformed embedding during index recovery.")
                continue
            ids.append(int(getattr(chunk, "id")))
            vectors.append(vector.copy())

        with self._lock:
            # Keep an already loaded, ID-consistent index in place. A fresh/corrupt or
            # out-of-sync index is rebuilt from SQLite below.
            expected_ids = set(ids)
            try:
                indexed_ids = set(
                    int(value)
                    for value in faiss.vector_to_array(self._index.id_map).tolist()
                )
            except Exception:
                indexed_ids = set()
            if indexed_ids == expected_ids and len(indexed_ids) == self._index.ntotal:
                return
            rebuilt = self._new_empty_index()
            self._index = rebuilt
            if ids:
                matrix = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
                norms = np.linalg.norm(matrix, axis=1)
                valid = norms > 0
                if not np.all(valid):
                    logger.warning("Skipping zero-norm embeddings during index recovery.")
                    matrix, norms = matrix[valid], norms[valid]
                    ids = [value for value, keep in zip(ids, valid.tolist()) if keep]
                if ids:
                    matrix /= norms[:, None]
                    self._index.add_with_ids(
                        matrix, np.asarray(ids, dtype=np.int64)
                    )
            self._save()

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        allowed_chunk_ids: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Return top_k (chunk_id, cosine_similarity_score) pairs."""
        with self._lock:
            if self._index.ntotal == 0 or top_k <= 0:
                return []

            q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
            if q.shape[1] != self.dimension:
                raise ValueError(f"Query dimension must be {self.dimension}, got {q.shape[1]}.")
            if not np.all(np.isfinite(q)):
                raise ValueError("Query vector must contain only finite values.")
            norm = float(np.linalg.norm(q))
            if norm == 0:
                return []
            q /= norm

            if allowed_chunk_ids is not None:
                if not allowed_chunk_ids:
                    return []
                # Scan the whole flat index so document filtering cannot hide eligible hits.
                fetch_k = int(self._index.ntotal)
                scores, ids = self._index.search(q, fetch_k)
                results: List[Tuple[int, float]] = []
                for chunk_id, score in zip(ids[0].tolist(), scores[0].tolist()):
                    if chunk_id != -1 and chunk_id in allowed_chunk_ids:
                        results.append((int(chunk_id), float(score)))
                        if len(results) >= top_k:
                            break
                return results

            fetch_k = min(int(self._index.ntotal), top_k)
            scores, ids = self._index.search(q, fetch_k)
            return [
                (int(chunk_id), float(score))
                for chunk_id, score in zip(ids[0].tolist(), scores[0].tolist())
                if chunk_id != -1
            ]
