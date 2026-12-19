"""Format-specific document extractors using PyMuPDF, python-docx, standard TXT, and Pandas."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import pandas as pd
import pymupdf

from app.core.exceptions import IngestionError, UnsupportedFileError

_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[IVX]+)\.\s+[A-Z][^\n]{2,80}$")


@dataclass(slots=True)
class ExtractedSegment:
    """Normalized extracted text segment with source location metadata."""

    text: str
    page_number: Optional[int] = None
    section_label: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Normalize line endings, strip control chars, and collapse excessive whitespace."""
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTINEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def extract_pdf(file_path: Path) -> List[ExtractedSegment]:
    """Extract cleaned text page-by-page from a PDF using PyMuPDF."""
    segments: List[ExtractedSegment] = []
    try:
        with pymupdf.open(str(file_path)) as doc:
            total_pages = len(doc)
            if total_pages == 0:
                raise IngestionError(f"PDF '{file_path.name}' contains zero pages.")
            for page_idx, page in enumerate(doc):
                raw_text = page.get_text("text") or ""
                cleaned = clean_text(raw_text)
                if cleaned:
                    page_num = page_idx + 1
                    segments.append(
                        ExtractedSegment(
                            text=cleaned,
                            page_number=page_num,
                            section_label=f"Page {page_num}",
                            metadata={
                                "source_type": "pdf",
                                "page": page_num,
                                "total_pages": total_pages,
                            },
                        )
                    )
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"Failed to parse PDF '{file_path.name}': {exc}") from exc

    if not segments:
        raise IngestionError(
            f"No extractable text found in PDF '{file_path.name}'. Empty or image-only PDFs are rejected."
        )
    return segments


def _iter_docx_blocks(parent: DocxDocument):
    parent_elm = parent.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def extract_docx(file_path: Path) -> List[ExtractedSegment]:
    """Extract paragraphs, headings, and tables in reading order from a DOCX file."""
    try:
        doc = docx.Document(str(file_path))
    except Exception as exc:
        raise IngestionError(f"Failed to parse DOCX '{file_path.name}': {exc}") from exc

    segments: List[ExtractedSegment] = []
    current_heading = "Document Body"
    buffer: List[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = clean_text("\n\n".join(buffer))
            if joined:
                segments.append(
                    ExtractedSegment(
                        text=joined,
                        page_number=None,
                        section_label=current_heading,
                        metadata={"source_type": "docx", "section": current_heading},
                    )
                )
            buffer.clear()

    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = clean_text(block.text)
            if not text:
                continue
            style_name = (block.style.name if block.style else "") or ""
            if style_name.lower().startswith("heading"):
                flush_buffer()
                current_heading = text[:120]
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(block, Table):
            rows_text: List[str] = []
            headers: List[str] = []
            for row_idx, row in enumerate(block.rows):
                cells = [clean_text(cell.text).replace("\n", " ") for cell in row.cells]
                if not any(cells):
                    continue
                if row_idx == 0:
                    headers = cells
                    rows_text.append(" | ".join(cells))
                elif headers and len(headers) == len(cells):
                    pairs = [f"{h}: {v}" for h, v in zip(headers, cells) if v]
                    if pairs:
                        rows_text.append(" | ".join(pairs))
                else:
                    rows_text.append(" | ".join(cells))
            if rows_text:
                buffer.append("\n".join(rows_text))

    flush_buffer()
    if not segments:
        raise IngestionError(f"No extractable text found in DOCX '{file_path.name}'.")
    return segments


def _is_txt_heading(line: str, next_line: Optional[str]) -> Optional[str]:
    """Detect Markdown, underlined, uppercase, or numbered section headings in plain text."""
    stripped = line.strip()
    if not stripped:
        return None
    md_match = _MD_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(1).strip()[:120]
    if next_line and re.fullmatch(r"[=\-]{3,}", next_line.strip()):
        return stripped[:120]
    if _NUMBERED_HEADING_RE.match(stripped):
        return stripped[:120]
    if 3 <= len(stripped) <= 70 and stripped.isupper() and any(c.isalpha() for c in stripped):
        return stripped[:120]
    return None


def extract_txt(file_path: Path) -> List[ExtractedSegment]:
    """Extract cleaned text from a TXT file while preserving headings and paragraph breaks."""
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:8192]:
        raise IngestionError(f"TXT file '{file_path.name}' contains binary null bytes.")

    text: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise IngestionError(f"Failed to decode TXT '{file_path.name}' as UTF-8 or Latin-1.")

    cleaned = clean_text(text)
    if not cleaned:
        raise IngestionError(f"No extractable text found in TXT '{file_path.name}'.")

    lines = cleaned.split("\n")
    segments: List[ExtractedSegment] = []
    current_heading = "Document Body"
    buffer: List[str] = []
    skip_next = False

    def flush_buffer() -> None:
        if buffer:
            joined = clean_text("\n".join(buffer))
            if joined:
                segments.append(
                    ExtractedSegment(
                        text=joined,
                        page_number=None,
                        section_label=current_heading,
                        metadata={"source_type": "txt", "section": current_heading},
                    )
                )
            buffer.clear()

    for idx, line in enumerate(lines):
        if skip_next:
            skip_next = False
            continue
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        detected_heading = _is_txt_heading(line, next_line)
        if detected_heading:
            flush_buffer()
            current_heading = detected_heading
            buffer.append(detected_heading)
            if next_line and re.fullmatch(r"[=\-]{3,}", next_line.strip()):
                skip_next = True
        else:
            buffer.append(line)

    flush_buffer()
    if not segments:
        raise IngestionError(f"No extractable text found in TXT '{file_path.name}'.")
    return segments


def _dataframe_to_segments(
    df: pd.DataFrame, *, source_type: str, rows_per_segment: int = 20
) -> List[ExtractedSegment]:
    if df.empty or len(df.columns) == 0:
        return []
    df = df.fillna("")
    columns = [clean_text(str(col)) or f"col_{i}" for i, col in enumerate(df.columns)]
    segments: List[ExtractedSegment] = []

    total_rows = len(df)
    for start in range(0, total_rows, rows_per_segment):
        end = min(start + rows_per_segment, total_rows)
        chunk_df = df.iloc[start:end]
        lines: List[str] = []
        for row_offset, (_, row) in enumerate(chunk_df.iterrows(), start=start + 1):
            parts = [
                f"{col}: {clean_text(str(val))}"
                for col, val in zip(columns, row.tolist())
                if clean_text(str(val)) != ""
            ]
            if parts:
                lines.append(f"Row {row_offset} | " + " | ".join(parts))

        if lines:
            label = f"Rows {start + 1}-{end}"
            segments.append(
                ExtractedSegment(
                    text="\n".join(lines),
                    page_number=None,
                    section_label=label,
                    metadata={
                        "source_type": source_type,
                        "row_start": start + 1,
                        "row_end": end,
                        "row_count": len(lines),
                        "columns": columns,
                    },
                )
            )
    return segments


def extract_csv(file_path: Path) -> List[ExtractedSegment]:
    """Extract structured row blocks from a CSV file using Pandas, preserving column names."""
    df: Optional[pd.DataFrame] = None
    last_exc: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(file_path, dtype=str, encoding=encoding)
            break
        except Exception as exc:
            last_exc = exc
    if df is None:
        raise IngestionError(f"Failed to parse CSV '{file_path.name}': {last_exc}") from last_exc

    segments = _dataframe_to_segments(df, source_type="csv")
    if not segments:
        raise IngestionError(f"No rows with content found in CSV '{file_path.name}'.")
    return segments


def extract_document(file_path: Path, file_type: str) -> List[ExtractedSegment]:
    """Dispatch extraction based on validated file_type."""
    extractors = {
        "pdf": extract_pdf,
        "docx": extract_docx,
        "txt": extract_txt,
        "csv": extract_csv,
    }
    extractor = extractors.get(file_type.lower())
    if extractor is None:
        raise UnsupportedFileError(f"Unsupported file type '{file_type}'.")
    return extractor(file_path)
