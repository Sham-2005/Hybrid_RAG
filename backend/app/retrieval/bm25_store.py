"""BM25 sparse keyword index backed by safe JSON corpus persistence."""

import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Deterministic alphanumeric lowercase tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    """Thread-safe BM25Okapi keyword store synchronized with SQLite chunk IDs."""

    def __init__(self, store_path: Path):
        self.store_path = store_path.with_suffix(".json")
        self._lock = threading.RLock()
        self._chunk_ids: List[int] = []
        self._tokens: List[List[str]] = []
        self._id_to_pos: Dict[int, int] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._load()

    def _rebuild_engine(self) -> None:
        self._id_to_pos = {cid: idx for idx, cid in enumerate(self._chunk_ids)}
        if any(self._tokens):
            self._bm25 = BM25Okapi(self._tokens)
        else:
            self._bm25 = None

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            payload = json.loads(self.store_path.read_text(encoding="utf-8"))
            chunk_ids = [int(c) for c in payload.get("chunk_ids", [])]
            tokens = [list(t) for t in payload.get("tokens", [])]
            if len(chunk_ids) == len(tokens):
                self._chunk_ids = chunk_ids
                self._tokens = tokens
                self._rebuild_engine()
                logger.info("Loaded BM25 index from %s (%d chunks).", self.store_path, len(chunk_ids))
        except Exception as exc:
            logger.warning("Failed to load BM25 store (%s); starting empty.", exc)

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_suffix(".json.tmp")
        payload = {"chunk_ids": self._chunk_ids, "tokens": self._tokens}
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, self.store_path)

    @property
    def total_documents(self) -> int:
        with self._lock:
            return len(self._chunk_ids)

    def add_chunks(self, items: Sequence[Tuple[int, str]]) -> None:
        """Add or update (chunk_id, content) pairs and rebuild BM25 stats."""
        if not items:
            return
        with self._lock:
            incoming_ids = {cid for cid, _ in items}
            if any(cid in self._id_to_pos for cid in incoming_ids):
                kept = [
                    (cid, toks)
                    for cid, toks in zip(self._chunk_ids, self._tokens)
                    if cid not in incoming_ids
                ]
                self._chunk_ids = [cid for cid, _ in kept]
                self._tokens = [toks for _, toks in kept]

            for cid, text in items:
                self._chunk_ids.append(int(cid))
                self._tokens.append(tokenize(text))

            self._rebuild_engine()
            self._save()

    def remove_ids(self, chunk_ids: Sequence[int]) -> int:
        """Remove chunk IDs and rebuild BM25 index."""
        if not chunk_ids:
            return 0
        remove_set = {int(c) for c in chunk_ids}
        with self._lock:
            before = len(self._chunk_ids)
            kept = [
                (cid, toks)
                for cid, toks in zip(self._chunk_ids, self._tokens)
                if cid not in remove_set
            ]
            self._chunk_ids = [cid for cid, _ in kept]
            self._tokens = [toks for _, toks in kept]
            self._rebuild_engine()
            self._save()
            return before - len(self._chunk_ids)

    def reset_from_chunks(self, items: Sequence[Tuple[int, str]]) -> None:
        """Rebuild entire BM25 store from an authoritative list of (chunk_id, text)."""
        with self._lock:
            self._chunk_ids = [int(cid) for cid, _ in items]
            self._tokens = [tokenize(text) for _, text in items]
            self._rebuild_engine()
            self._save()

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_chunk_ids: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Return top_k (chunk_id, bm25_score) pairs sorted descending."""
        query_tokens = tokenize(query)
        if not query_tokens or top_k <= 0:
            return []

        with self._lock:
            if self._bm25 is None or not self._chunk_ids:
                return []
            if allowed_chunk_ids is not None and not allowed_chunk_ids:
                return []

            scores = self._bm25.get_scores(query_tokens)
            scored: List[Tuple[int, float]] = []
            for idx, score in enumerate(scores):
                score_val = float(score)
                if not any(token in self._tokens[idx] for token in query_tokens):
                    continue
                cid = self._chunk_ids[idx]
                if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                    continue
                scored.append((cid, score_val))

            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:top_k]
