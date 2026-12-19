"""Phase 2 semantic embedding generation, normalization, deduplication, and SQLite persistence."""

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Sequence

import numpy as np

from app.core.exceptions import EmbeddingError
from app.db.repositories import DocumentRepository
from app.ml.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def vector_to_bytes(vector: np.ndarray) -> bytes:
    """Serialize a 1D float32 numpy vector into raw bytes for SQLite BLOB storage."""
    arr = np.ascontiguousarray(vector, dtype=np.float32)
    return arr.tobytes()


def bytes_to_vector(blob: bytes, dimension: int) -> np.ndarray:
    """Deserialize raw float32 bytes back into a 1D numpy array."""
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.shape[0] != dimension:
        raise EmbeddingError(
            f"Persisted vector dimension mismatch: expected {dimension}, got {arr.shape[0]}."
        )
    return arr.copy()


@dataclass(slots=True)
class EmbeddingBatchResult:
    total_chunks: int
    newly_embedded: int
    reused_from_cache: int
    dimension: int
    model_name: str
    normalized: bool


class EmbeddingService:
    """Generates and persists normalized local all-MiniLM-L6-v2 embeddings in batches."""

    def __init__(
        self,
        *,
        doc_repo: DocumentRepository,
        model_registry: ModelRegistry,
        batch_size: int = 32,
        normalize: bool = True,
    ):
        self.doc_repo = doc_repo
        self.model_registry = model_registry
        self.batch_size = batch_size
        self.normalize = normalize

    def generate_and_attach_embeddings(
        self,
        chunks: List[Dict[str, Any]],
        *,
        force_reembed: bool = False,
    ) -> EmbeddingBatchResult:
        """Populate embedding_blob, dim, and status on chunk dicts with batching & deduplication."""
        if not chunks:
            return EmbeddingBatchResult(
                total_chunks=0,
                newly_embedded=0,
                reused_from_cache=0,
                dimension=self.model_registry.embedding_dimension,
                model_name=self.model_registry.embedding_model_name,
                normalized=self.normalize,
            )

        model_name = self.model_registry.embedding_model_name
        reusable: Dict[str, tuple[bytes, int, bool]] = {}
        if not force_reembed:
            hashes = [c["content_hash"] for c in chunks]
            reusable = self.doc_repo.find_reusable_embeddings(
                hashes, model_name, normalized=self.normalize
            )

        reused_count = 0
        pending_by_hash: Dict[str, List[Dict[str, Any]]] = {}

        for chunk in chunks:
            chash = chunk["content_hash"]
            if not force_reembed and chash in reusable and bool(reusable[chash][2]) == self.normalize:
                blob, dim, is_norm = reusable[chash]
                chunk["embedding_blob"] = blob
                chunk["embedding_dim"] = dim
                chunk["embedding_model"] = model_name
                chunk["is_normalized"] = is_norm
                chunk["embedding_status"] = "reused"
                chunk["embedding_error"] = None
                reused_count += 1
            else:
                pending_by_hash.setdefault(chash, []).append(chunk)

        unique_hashes = list(pending_by_hash.keys())
        newly_embedded = 0
        expected_dim = self.model_registry.embedding_dimension

        if unique_hashes:
            unique_texts = [pending_by_hash[h][0]["chunk_content"] for h in unique_hashes]
            try:
                all_vectors: List[np.ndarray] = []
                for start in range(0, len(unique_texts), self.batch_size):
                    batch_texts = unique_texts[start : start + self.batch_size]
                    vectors = self._encode_batch(batch_texts)
                    all_vectors.append(vectors)

                combined = np.vstack(all_vectors) if all_vectors else np.empty((0, expected_dim), dtype=np.float32)
                expected_dim = self.model_registry.embedding_dimension
                if combined.ndim != 2 or combined.shape[0] != len(unique_hashes) or combined.shape[1] != expected_dim:
                    raise EmbeddingError(
                        f"Embedding shape mismatch: expected ({len(unique_hashes)}, {expected_dim}), got {combined.shape}."
                    )
                if not np.all(np.isfinite(combined)):
                    raise EmbeddingError("Generated embeddings contain NaN or Inf values.")

                for idx, chash in enumerate(unique_hashes):
                    vec = combined[idx]
                    if self.normalize:
                        norm = float(np.linalg.norm(vec))
                        if norm == 0.0:
                            raise EmbeddingError("Zero-norm embedding produced for non-empty chunk.")
                        vec = (vec / norm).astype(np.float32)

                    blob = vector_to_bytes(vec)
                    for copy_idx, target_chunk in enumerate(pending_by_hash[chash]):
                        target_chunk["embedding_blob"] = blob
                        target_chunk["embedding_dim"] = expected_dim
                        target_chunk["embedding_model"] = model_name
                        target_chunk["is_normalized"] = self.normalize
                        target_chunk["embedding_status"] = "completed" if copy_idx == 0 else "reused"
                        target_chunk["embedding_error"] = None
                        if copy_idx == 0:
                            newly_embedded += 1
                        else:
                            reused_count += 1
            except Exception as exc:
                logger.exception("Batch embedding generation failed: %s", exc)
                err_msg = str(exc)
                for chash in unique_hashes:
                    for target_chunk in pending_by_hash[chash]:
                        target_chunk["embedding_blob"] = None
                        target_chunk["embedding_dim"] = None
                        target_chunk["embedding_model"] = model_name
                        target_chunk["is_normalized"] = self.normalize
                        target_chunk["embedding_status"] = "failed"
                        target_chunk["embedding_error"] = err_msg
                if isinstance(exc, EmbeddingError):
                    raise
                raise EmbeddingError(f"Embedding generation failed: {err_msg}") from exc

        return EmbeddingBatchResult(
            total_chunks=len(chunks),
            newly_embedded=newly_embedded,
            reused_from_cache=reused_count,
            dimension=expected_dim,
            model_name=model_name,
            normalized=self.normalize,
        )

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Encode one batch of texts using the local SentenceTransformer model."""
        model = self.model_registry.load_embedder()
        vectors = model.encode(
            list(texts),
            batch_size=len(texts),
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
