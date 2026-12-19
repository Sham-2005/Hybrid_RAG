"""Integration tests for Phase 2 chunking, local all-MiniLM-L6-v2 persistence, and reprocessing."""

import io
from fastapi.testclient import TestClient
import pymupdf

from app.main import create_app


def _make_long_multipage_pdf() -> bytes:
    doc = pymupdf.open()
    page1 = doc.new_page()
    # ~620 words across two textboxes so all words fit on Page 1 and split into >= 2 chunks
    words = [f"alpha{i}" for i in range(620)]
    rc1 = page1.insert_textbox(pymupdf.Rect(30, 30, 570, 400), " ".join(words[:310]), fontsize=9)
    rc2 = page1.insert_textbox(pymupdf.Rect(30, 410, 570, 800), " ".join(words[310:]), fontsize=9)
    assert rc1 >= 0 and rc2 >= 0

    page2 = doc.new_page()
    page2.insert_text((40, 40), "Page two discusses SQLite embedding persistence and reprocessing.")
    data = doc.tobytes()
    doc.close()
    return data


def test_phase2_upload_chunk_embed_reprocess_and_inspect(temp_settings):
    app = create_app(temp_settings, preload_models=False)
    with TestClient(app) as client:
        # 1. Health reports Phase 2 chunking + MiniLM config
        health = client.get("/api/v1/health").json()
        assert health["chunking"]["chunk_size_tokens"] == 500
        assert health["chunking"]["chunk_overlap_tokens"] == 100
        assert health["embedding_model"]["name"] == "sentence-transformers/all-MiniLM-L6-v2"

        # 2. Upload multi-page PDF
        pdf_bytes = _make_long_multipage_pdf()
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("long_doc.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up.status_code == 202
        doc_id = up.json()["document"]["id"]

        # 3. Verify document processed with chunks & embeddings
        doc = client.get(f"/api/v1/documents/{doc_id}").json()
        assert doc["status"] == "processed"
        assert doc["embedding_status"] == "completed"
        assert doc["segment_count"] == 2
        assert doc["chunk_count"] >= 3
        assert doc["embedded_chunk_count"] == doc["chunk_count"]

        # 4. Inspect chunk metadata & normalized 384-d vector preview
        chunks_resp = client.get(
            f"/api/v1/documents/{doc_id}/chunks?include_embedding_preview=true"
        )
        assert chunks_resp.status_code == 200
        items = chunks_resp.json()["items"]
        assert len(items) == doc["chunk_count"]

        for idx, item in enumerate(items):
            assert item["document_id"] == doc_id
            assert item["document_name"] == "long_doc.pdf"
            assert item["chunk_id"]
            assert item["chunk_index"] == idx
            assert item["page_number"] in (1, 2)
            assert item["embedding_status"] in ("completed", "reused")
            assert item["embedding_dim"] == 384
            assert abs(item["embedding_norm"] - 1.0) < 1e-3
            assert len(item["embedding_preview"]) == 8

        # 5. Reprocess with identical settings -> all embeddings reused from SQLite cache
        reproc_same = client.post(
            f"/api/v1/documents/{doc_id}/reprocess",
            json={"chunk_size": 500, "chunk_overlap": 100, "force_reembed": False},
        )
        assert reproc_same.status_code == 200
        reproc_data = reproc_same.json()
        assert reproc_data["newly_embedded"] == 0
        assert reproc_data["reused_from_cache"] == reproc_data["chunk_count"]

        # 6. Reprocess with custom chunk size (250 tokens, 50 overlap)
        reproc_custom = client.post(
            f"/api/v1/documents/{doc_id}/reprocess",
            json={"chunk_size": 250, "chunk_overlap": 50, "force_reembed": False},
        )
        assert reproc_custom.status_code == 200
        assert reproc_custom.json()["chunk_count"] > doc["chunk_count"]
