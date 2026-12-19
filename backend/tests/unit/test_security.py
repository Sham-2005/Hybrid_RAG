"""Unit tests for security helpers: extension, MIME type, signature, size limit, and path safety."""

import io
import zipfile
import pytest

from app.core.exceptions import FileTooLargeError, UnsupportedFileError, ValidationError
from app.core.security import (
    SlidingWindowRateLimiter,
    detect_file_type,
    sanitize_filename,
    validate_file_content,
    validate_mime_type,
)


def test_sliding_window_rate_limit_and_expiry():
    limiter = SlidingWindowRateLimiter(limit=2, window_seconds=60)
    assert limiter.allow("client", now=0)
    assert limiter.allow("client", now=1)
    assert not limiter.allow("client", now=2)
    assert limiter.allow("client", now=60)


def _make_minimal_zip_with_docx_entry() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


def test_sanitize_filename_prevents_path_traversal():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("my report (final)!.docx") == "my_report_final_.docx"


def test_sanitize_filename_rejects_empty():
    with pytest.raises(ValidationError):
        sanitize_filename("")


def test_detect_file_type_supported_and_unsupported():
    assert detect_file_type("notes.PDF") == "pdf"
    assert detect_file_type("spec.docx") == "docx"
    assert detect_file_type("readme.txt") == "txt"
    assert detect_file_type("data.csv") == "csv"
    with pytest.raises(UnsupportedFileError):
        detect_file_type("script.exe")
    with pytest.raises(UnsupportedFileError):
        detect_file_type("spreadsheet.xlsx")


def test_validate_mime_type():
    assert validate_mime_type("application/pdf", "pdf") == "application/pdf"
    assert validate_mime_type("text/plain; charset=utf-8", "txt") == "text/plain"
    assert validate_mime_type("text/csv", "csv") == "text/csv"

    with pytest.raises(UnsupportedFileError):
        validate_mime_type("image/png", "pdf")

    with pytest.raises(UnsupportedFileError):
        validate_mime_type("application/pdf", "txt")


def test_validate_file_content_signatures_and_size():
    pdf_digest = validate_file_content(b"%PDF-1.7 sample", "pdf", 1024)
    assert len(pdf_digest) == 64

    docx_digest = validate_file_content(_make_minimal_zip_with_docx_entry(), "docx", 4096)
    assert len(docx_digest) == 64

    txt_digest = validate_file_content(b"Plain text content", "txt", 1024)
    assert len(txt_digest) == 64

    csv_digest = validate_file_content(b"col1,col2\na,b\n", "csv", 1024)
    assert len(csv_digest) == 64

    with pytest.raises(ValidationError):
        validate_file_content(b"", "txt", 1024)

    with pytest.raises(ValidationError):
        validate_file_content(b"   \n\t  ", "txt", 1024)

    with pytest.raises(UnsupportedFileError):
        validate_file_content(b"NOT_A_PDF", "pdf", 1024)

    with pytest.raises(UnsupportedFileError):
        validate_file_content(b"NOT_A_ZIP", "docx", 1024)

    # Valid ZIP but missing word/document.xml
    bad_zip_buf = io.BytesIO()
    with zipfile.ZipFile(bad_zip_buf, "w") as zf:
        zf.writestr("random.txt", "hello")
    with pytest.raises(UnsupportedFileError):
        validate_file_content(bad_zip_buf.getvalue(), "docx", 4096)

    with pytest.raises(UnsupportedFileError):
        validate_file_content(b"hello\x00world", "txt", 1024)

    with pytest.raises(FileTooLargeError):
        validate_file_content(b"%PDF-1.7 " + b"x" * 100, "pdf", 20)
