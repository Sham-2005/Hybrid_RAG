"""Security helpers for file upload validation, MIME/signature checks, hashing, and path safety."""

import hashlib
from collections import defaultdict, deque
import io
from pathlib import Path
import re
import threading
import time
from typing import Dict, Optional, Set
import zipfile

from app.core.exceptions import FileTooLargeError, UnsupportedFileError, ValidationError

ALLOWED_EXTENSIONS: Set[str] = {"pdf", "docx", "txt", "csv"}

ALLOWED_MIME_TYPES: Dict[str, Set[str]] = {
    "pdf": {"application/pdf", "application/x-pdf"},
    "docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
    },
    "txt": {"text/plain", "text/markdown"},
    "csv": {"text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"},
}

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class SlidingWindowRateLimiter:
    """Small per-process sliding-window limiter for single-instance deployments."""

    def __init__(self, limit: int, window_seconds: int = 60):
        self.limit = limit
        self.window_seconds = window_seconds
        self._requests = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_key: str, *, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._lock:
            events = self._requests[client_key]
            while events and current - events[0] >= self.window_seconds:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(current)
            return True


def sanitize_filename(raw_filename: str) -> str:
    """Normalize a user-supplied filename to prevent path traversal or unsafe characters."""
    if not raw_filename:
        raise ValidationError("Filename cannot be empty.")

    base = Path(raw_filename).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        raise ValidationError("Filename contains no valid characters.")
    return cleaned[:200]


def detect_file_type(filename: str) -> str:
    """Validate and extract normalized lowercase file extension."""
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '.{ext or 'none'}'. Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    return ext


def validate_mime_type(content_type: Optional[str], file_type: str) -> str:
    """Validate uploaded Content-Type against expected MIME types for the extension."""
    if not content_type:
        # Default canonical MIME when omitted by raw CLI clients; signature check still runs
        return sorted(ALLOWED_MIME_TYPES[file_type])[0]

    normalized = content_type.split(";", 1)[0].strip().lower()
    allowed = ALLOWED_MIME_TYPES.get(file_type, set())
    if normalized not in allowed:
        raise UnsupportedFileError(
            f"MIME type '{normalized}' is not valid for '.{file_type}' files."
        )
    return normalized


def _validate_text_bytes(file_bytes: bytes, label: str) -> None:
    if b"\x00" in file_bytes[:8192]:
        raise UnsupportedFileError(f"Invalid {label} file: binary null bytes detected.")
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            if not text.strip():
                raise ValidationError(f"Uploaded {label} file contains no readable text.")
            return
        except UnicodeDecodeError:
            continue
    raise UnsupportedFileError(f"Invalid {label} encoding: file must be UTF-8 or Latin-1 text.")


def validate_file_content(file_bytes: bytes, file_type: str, max_bytes: int) -> str:
    """Verify file size, magic bytes / structural signature, and return SHA-256 digest."""
    if not file_bytes:
        raise ValidationError("Uploaded file is empty.")

    if len(file_bytes) > max_bytes:
        raise FileTooLargeError(
            f"File size ({len(file_bytes)} bytes) exceeds maximum limit of {max_bytes} bytes."
        )

    if file_type == "pdf":
        stripped = file_bytes.lstrip()
        if not stripped.startswith(b"%PDF-"):
            raise UnsupportedFileError("Invalid PDF signature: file header does not match %PDF-.")
    elif file_type == "docx":
        if not file_bytes.startswith(b"PK\x03\x04"):
            raise UnsupportedFileError(
                "Invalid DOCX signature: expected Office Open XML ZIP container."
            )
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise UnsupportedFileError(
                        "Invalid DOCX structure: missing word/document.xml."
                    )
        except zipfile.BadZipFile as exc:
            raise UnsupportedFileError("Corrupted DOCX archive: invalid ZIP structure.") from exc
    elif file_type == "txt":
        _validate_text_bytes(file_bytes, "TXT")
    elif file_type == "csv":
        _validate_text_bytes(file_bytes, "CSV")

    return hashlib.sha256(file_bytes).hexdigest()
