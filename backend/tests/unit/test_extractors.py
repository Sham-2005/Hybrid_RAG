"""Unit tests for Phase 1 extractors: PDF (PyMuPDF), DOCX (python-docx), TXT, and CSV (Pandas)."""

from pathlib import Path
import docx
import pandas as pd
import pymupdf
import pytest

from app.core.exceptions import IngestionError
from app.ingestion.extractors import clean_text, extract_document


def test_clean_text_normalizes_whitespace():
    raw = "Line   one\t\twith   spaces\r\n\r\n\r\n\r\nLine two   "
    assert clean_text(raw) == "Line one with spaces\n\nLine two"


def test_extract_pdf_preserves_pages_and_cleans_text(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Introduction   to   Retrievo AI.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Phase 1 extracts clean text per page.")
    doc.save(str(pdf_path))
    doc.close()

    segments = extract_document(pdf_path, "pdf")
    assert len(segments) == 2
    assert segments[0].page_number == 1
    assert segments[0].section_label == "Page 1"
    assert "Introduction to Retrievo AI." in segments[0].text
    assert segments[1].page_number == 2
    assert segments[1].metadata["total_pages"] == 2


def test_extract_docx_preserves_headings_and_tables(tmp_path: Path):
    docx_path = tmp_path / "sample.docx"
    d = docx.Document()
    d.add_heading("Architecture Overview", level=1)
    d.add_paragraph("Retrievo AI parses DOCX files reliably.")
    table = d.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Component"
    table.rows[0].cells[1].text = "Technology"
    table.rows[1].cells[0].text = "Database"
    table.rows[1].cells[1].text = "SQLite"
    d.save(str(docx_path))

    segments = extract_document(docx_path, "docx")
    assert len(segments) == 1
    assert segments[0].section_label == "Architecture Overview"
    assert "Component: Database | Technology: SQLite" in segments[0].text


def test_extract_txt_preserves_headings_and_paragraphs(tmp_path: Path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        "# System Overview\n\nRetrievo AI   processes   plain text.\n\n"
        "## Storage Layer\nMetadata is stored in SQLite.\n",
        encoding="utf-8",
    )

    segments = extract_document(txt_path, "txt")
    assert len(segments) == 2
    assert segments[0].section_label == "System Overview"
    assert "Retrievo AI processes plain text." in segments[0].text
    assert segments[1].section_label == "Storage Layer"
    assert "Metadata is stored in SQLite." in segments[1].text


def test_extract_csv_preserves_columns_and_row_relationships(tmp_path: Path):
    csv_path = tmp_path / "employees.csv"
    df = pd.DataFrame(
        [
            {"name": "Alice", "department": "Engineering", "role": "ML Lead"},
            {"name": "Bob", "department": "Security", "role": "Auditor"},
        ]
    )
    df.to_csv(csv_path, index=False)

    segments = extract_document(csv_path, "csv")
    assert len(segments) == 1
    assert segments[0].section_label == "Rows 1-2"
    assert "Row 1 | name: Alice | department: Engineering | role: ML Lead" in segments[0].text
    assert "Row 2 | name: Bob | department: Security | role: Auditor" in segments[0].text
    assert segments[0].metadata["columns"] == ["name", "department", "role"]


def test_extract_empty_and_corrupted_documents_raise_ingestion_error(tmp_path: Path):
    # Blank PDF (no text)
    blank_pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()
    with pytest.raises(IngestionError):
        extract_document(blank_pdf, "pdf")

    # Corrupted PDF
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.7 corrupted_body")
    with pytest.raises(IngestionError):
        extract_document(corrupt_pdf, "pdf")

    # Empty DOCX
    empty_docx = tmp_path / "empty.docx"
    docx.Document().save(str(empty_docx))
    with pytest.raises(IngestionError):
        extract_document(empty_docx, "docx")

    # Empty TXT
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(IngestionError):
        extract_document(empty_txt, "txt")

    # Headers-only CSV (no rows)
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("col1,col2\n", encoding="utf-8")
    with pytest.raises(IngestionError):
        extract_document(empty_csv, "csv")
