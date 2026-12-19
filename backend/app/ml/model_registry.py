"""Thread-safe registry for local SentenceTransformer and Cross-Encoder models."""

import logging
import threading
from typing import List, Optional, Sequence

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
import torch

logger = logging.getLogger(__name__)


def _resolve_device(requested: str) -> str:
    if requested and requested.lower() != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


class ModelRegistry:
    """Manages local embedding (all-MiniLM-L6-v2) and reranker (BAAI/bge-reranker-base) models."""

    def __init__(
        self,
        *,
        embedding_model_name: str,
        reranker_model_name: str,
        device: str = "auto",
    ):
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.device = _resolve_device(device)
        self._lock = threading.RLock()
        self._embedder: Optional[SentenceTransformer] = None
        self._reranker: Optional[CrossEncoder] = None
        self._embedding_dim: int = 384

    def load_embedder(self) -> SentenceTransformer:
        with self._lock:
            if self._embedder is None:
                logger.info(
                    "Loading local embedding model '%s' on device '%s'...",
                    self.embedding_model_name,
                    self.device,
                )
                model = SentenceTransformer(self.embedding_model_name, device=self.device)
                dim = (
                    model.get_embedding_dimension()
                    if hasattr(model, "get_embedding_dimension")
                    else model.get_sentence_embedding_dimension()
                )
                if dim:
                    self._embedding_dim = int(dim)
                self._embedder = model
                logger.info("Embedding model loaded (dim=%d).", self._embedding_dim)
            return self._embedder

    def load_reranker(self) -> CrossEncoder:
        with self._lock:
            if self._reranker is None:
                logger.info(
                    "Loading local cross-encoder reranker '%s' on device '%s'...",
                    self.reranker_model_name,
                    self.device,
                )
                self._reranker = CrossEncoder(
                    self.reranker_model_name,
                    max_length=512,
                    device=self.device,
                )
                logger.info("Cross-encoder reranker loaded.")
            return self._reranker

    def load_all(self) -> None:
        self.load_embedder()
        self.load_reranker()

    @property
    def embedding_dimension(self) -> int:
        return self._embedding_dim

    @property
    def is_embedder_loaded(self) -> bool:
        return self._embedder is not None

    @property
    def is_reranker_loaded(self) -> bool:
        return self._reranker is not None

    def encode_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        model = self.load_embedder()
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a 1D L2-normalized float32 embedding."""
        vectors = self.encode_texts([query], batch_size=1)
        return vectors[0]

    def score_pairs(self, query: str, passages: Sequence[str], *, batch_size: int = 16) -> List[float]:
        """Compute cross-encoder relevance scores for (query, passage) pairs."""
        if not passages:
            return []
        model = self.load_reranker()
        pairs = [(query, passage) for passage in passages]
        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            apply_softmax=False,
            convert_to_numpy=True,
        )
        return [float(s) for s in scores]
