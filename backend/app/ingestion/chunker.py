"""Configurable token-aware text splitting using LangChain Text Splitters."""

import hashlib
import re
from typing import Any, Dict, List, Sequence, Union
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.db.models import SegmentRecord
from app.ingestion.extractors import ExtractedSegment

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Count word and punctuation tokens deterministically."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def compute_content_hash(text: str) -> str:
    """Compute SHA-256 hash of chunk content for unchanged-content deduplication."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


class DocumentChunker:
    """Splits Phase 1 extracted segments into overlapping token-bounded chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=count_tokens,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        )

    def split_segments(
        self,
        segments: Sequence[Union[ExtractedSegment, SegmentRecord]],
        *,
        document_id: int,
        document_name: str,
    ) -> List[Dict[str, Any]]:
        """Split segments while preserving page numbers, headings, and document references."""
        chunks: List[Dict[str, Any]] = []
        chunk_index = 0

        for segment in segments:
            seg_text = segment.content if isinstance(segment, SegmentRecord) else segment.text
            pieces = self._splitter.split_text(seg_text)
            for piece in pieces:
                cleaned = piece.strip()
                if not cleaned:
                    continue

                base_meta = dict(segment.metadata)
                base_meta.update(
                    {
                        "document_id": document_id,
                        "document_name": document_name,
                        "page_number": segment.page_number,
                        "section_label": segment.section_label,
                    }
                )
                chunks.append(
                    {
                        "chunk_id": str(uuid.uuid4()),
                        "document_id": document_id,
                        "document_name": document_name,
                        "chunk_index": chunk_index,
                        "chunk_content": cleaned,
                        "token_count": count_tokens(cleaned),
                        "page_number": segment.page_number,
                        "section_label": segment.section_label,
                        "content_hash": compute_content_hash(cleaned),
                        "embedding_status": "pending",
                        "metadata": base_meta,
                    }
                )
                chunk_index += 1

        return chunks
