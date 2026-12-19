"""Integration tests for Phase 1 Document Ingestion, Validation, Viewing, and Deletion APIs."""

import io
from pathlib import Path
import zipfile

import docx
from fastapi.testclient import TestClient
import pymupdf

from app.main import create_app


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(heading: str, body: str) -> bytes:
    d = docx.Document()
    if heading:
        d.add_heading(heading, level=1)
    if body:
        d.add_paragraph(body)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_supported_formats_lifecycle_list_view_and_delete(temp_settings):
    app = create_app(temp_settings)
    with TestClient(app) as client:
        # 1. Health check reports Phase 1 readiness
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert set(health.json()["supported_formats"]) == {"csv", "docx", "pdf", "txt"}

        # 2. Upload PDF, DOCX, TXT, and CSV
        samples = [
            (
                "guide.pdf",
                _make_pdf_bytes(["Page one of Retrievo AI.", "Page two details."]),
                "application/pdf",
                "pdf",
            ),
            (
                "spec.docx",
                _make_docx_bytes("Design Goals", "Local document extraction using python-docx."),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "docx",
            ),
            (
                "notes.txt",
                b"# Release Notes\n\nPhase 1 supports plain text ingestion.\n",
                "text/plain",
                "txt",
            ),
            (
                "metrics.csv",
                b"service,status\ningestion,ready\nsqlite,connected\n",
                "text/csv",
                "csv",
            ),
        ]

        uploaded_ids = []
        for fname, content, mime, expected_type in samples:
            resp = client.post(
                "/api/v1/documents/upload",
                files={"file": (fname, io.BytesIO(content), mime)},
            )
            assert resp.status_code == 202, f"Upload failed for {fname}: {resp.text}"
            payload = resp.json()
            doc_id = payload["document"]["id"]
            uploaded_ids.append(doc_id)

            # View document metadata
            view_resp = client.get(f"/api/v1/documents/{doc_id}")
            assert view_resp.status_code == 200
            doc_data = view_resp.json()
            assert doc_data["status"] == "processed"
            assert doc_data["file_type"] == expected_type
            assert doc_data["mime_type"] == mime
            assert doc_data["word_count"] > 0
            assert doc_data["chunk_count"] >= 1
            assert doc_data["uuid"]

            # View extracted content & preserved metadata
            content_resp = client.get(f"/api/v1/documents/{doc_id}/content")
            assert content_resp.status_code == 200
            content_data = content_resp.json()
            assert content_data["total_segments"] >= 1
            assert content_data["full_text"]

            if expected_type == "pdf":
                assert doc_data["page_count"] == 2
                assert content_data["segments"][0]["page_number"] == 1
                assert content_data["segments"][1]["page_number"] == 2
            elif expected_type == "docx":
                assert content_data["segments"][0]["section_label"] == "Design Goals"
            elif expected_type == "txt":
                assert content_data["segments"][0]["section_label"] == "Release Notes"
            elif expected_type == "csv":
                assert "service: ingestion | status: ready" in content_data["full_text"]

        # 3. List documents
        list_resp = client.get("/api/v1/documents")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 4

        # 4. Stats check
        stats_resp = client.get("/api/v1/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["processed_documents"] == 4

        # 5. Delete every document and verify SQLite + disk cleanup
        for doc_id in uploaded_ids:
            del_resp = client.delete(f"/api/v1/documents/{doc_id}")
            assert del_resp.status_code == 200
            assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404

        assert list(Path(temp_settings.uploads_dir).iterdir()) == []
        assert client.get("/api/v1/documents").json()["total"] == 0


def test_invalid_duplicate_empty_and_corrupted_uploads(temp_settings):
    # Tighten size limit to 2 KB to test configurable size cap
    temp_settings.max_upload_size_mb = 1
    app = create_app(temp_settings)

    with TestClient(app) as client:
        # 1. Invalid extension
        bad_ext = client.post(
            "/api/v1/documents/upload",
            files={"file": ("malware.exe", io.BytesIO(b"MZ..."), "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        # 2. Mismatched MIME type
        bad_mime = client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.7 test"), "image/png")},
        )
        assert bad_mime.status_code == 415

        # 3. Corrupted PDF (bad signature & broken stream)
        bad_pdf_sig = client.post(
            "/api/v1/documents/upload",
            files={"file": ("fake.pdf", io.BytesIO(b"Not a real pdf"), "application/pdf")},
        )
        assert bad_pdf_sig.status_code == 415

        corrupt_pdf = client.post(
            "/api/v1/documents/upload",
            files={"file": ("broken.pdf", io.BytesIO(b"%PDF-1.7 \x00corrupt"), "application/pdf")},
        )
        assert corrupt_pdf.status_code == 415

        # 4. Corrupted DOCX (non-DOCX ZIP / malformed bytes)
        corrupt_docx = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "broken.docx",
                    io.BytesIO(b"PK\x03\x04corrupted_zip"),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert corrupt_docx.status_code == 415

        bad_zip_buf = io.BytesIO()
        with zipfile.ZipFile(bad_zip_buf, "w") as zf:
            zf.writestr("not_word.txt", "abc")
        fake_docx = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "fake.docx",
                    io.BytesIO(bad_zip_buf.getvalue()),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert fake_docx.status_code == 415

        # 5. Empty files (0-byte and whitespace-only)
        zero_txt = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
        )
        assert zero_txt.status_code == 400

        ws_txt = client.post(
            "/api/v1/documents/upload",
            files={"file": ("blank.txt", io.BytesIO(b"   \n\t "), "text/plain")},
        )
        assert ws_txt.status_code == 400

        # 6. Blank PDF (valid container, zero text -> ingestion marks failed with clear reason)
        blank_pdf_bytes = _make_pdf_bytes([""])
        blank_pdf_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("scanned.pdf", io.BytesIO(blank_pdf_bytes), "application/pdf")},
        )
        assert blank_pdf_resp.status_code == 202
        blank_id = blank_pdf_resp.json()["document"]["id"]
        blank_doc = client.get(f"/api/v1/documents/{blank_id}").json()
        assert blank_doc["status"] == "failed"
        assert "Check backend logs" in blank_doc["error_message"]

        # 7. Duplicate file detection via SHA-256
        valid_txt = b"Unique document content for SHA-256 deduplication test."
        first_up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("first.txt", io.BytesIO(valid_txt), "text/plain")},
        )
        assert first_up.status_code == 202

        dup_up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("renamed_copy.txt", io.BytesIO(valid_txt), "text/plain")},
        )
        assert dup_up.status_code == 409
        assert dup_up.json()["error"]["code"] == "DUPLICATE_DOCUMENT"

        # 8. Oversized file exceeds limit (> 1 MB)
        oversized = b"A" * (1024 * 1024 + 10)
        too_big = client.post(
            "/api/v1/documents/upload",
            files={"file": ("huge.txt", io.BytesIO(oversized), "text/plain")},
        )
        assert too_big.status_code == 413
