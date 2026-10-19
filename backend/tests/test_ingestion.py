"""
Tests for Document Ingestion Module — ContextIQ

Test Coverage:
  1. Valid UTF-8 TXT file extraction.
  2. Multi-page PDF extraction with page boundaries and 1-indexed numbering.
  3. Empty text file rejection.
  4. Unsupported file extension rejection.
  5. Corrupted or invalid PDF rejection.
  6. Non-existent file error handling.
  7. Whitespace-only text file rejection.
"""

from pathlib import Path
import pymupdf
import pytest

from app.ingestion import (
    DocumentPage,
    IngestedDocument,
    ingest_document,
)


def test_ingest_valid_txt(tmp_path: Path):
    """Verify that a valid UTF-8 TXT file is extracted with accurate page metadata."""
    txt_file = tmp_path / "sample.txt"
    sample_text = "ContextIQ: Evaluated Retrieval-Augmented Generation.\nSecond line of document."
    txt_file.write_text(sample_text, encoding="utf-8")

    result = ingest_document(txt_file)

    assert isinstance(result, IngestedDocument)
    assert result.filename == "sample.txt"
    assert result.file_type == "txt"
    assert result.total_pages == 1
    assert result.total_chars == len(sample_text)
    assert len(result.pages) == 1

    page = result.pages[0]
    assert isinstance(page, DocumentPage)
    assert page.page_number == 1
    assert page.text == sample_text
    assert page.metadata["source"] == "sample.txt"
    assert page.metadata["file_type"] == "txt"

    # Verify dict serialization
    result_dict = result.to_dict()
    assert isinstance(result_dict, dict)
    assert result_dict["filename"] == "sample.txt"
    assert len(result_dict["pages"]) == 1


def test_ingest_multipage_pdf(tmp_path: Path):
    """Verify that a multi-page PDF preserves page boundaries and 1-indexed page numbering."""
    # Programmatically generate a small 2-page PDF fixture
    pdf_path = tmp_path / "manual.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text((50, 72), "Section 1: Ingestion Pipeline Overview.")

    page2 = doc.new_page()
    page2.insert_text((50, 72), "Section 2: Vector Embeddings and FAISS Index.")

    doc.save(str(pdf_path))
    doc.close()

    result = ingest_document(pdf_path)

    assert isinstance(result, IngestedDocument)
    assert result.filename == "manual.pdf"
    assert result.file_type == "pdf"
    assert result.total_pages == 2
    assert len(result.pages) == 2

    # Page 1 checks
    assert result.pages[0].page_number == 1
    assert "Section 1: Ingestion Pipeline" in result.pages[0].text
    assert result.pages[0].metadata["source"] == "manual.pdf"
    assert result.pages[0].metadata["page"] == 1

    # Page 2 checks
    assert result.pages[1].page_number == 2
    assert "Section 2: Vector Embeddings" in result.pages[1].text
    assert result.pages[1].metadata["source"] == "manual.pdf"
    assert result.pages[1].metadata["page"] == 2


def test_ingest_empty_txt_file(tmp_path: Path):
    """Verify that an empty (0-byte) file raises a descriptive ValueError."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="File is empty"):
        ingest_document(empty_file)


def test_ingest_whitespace_only_txt_file(tmp_path: Path):
    """Verify that a text file containing only spaces or newlines is rejected."""
    blank_file = tmp_path / "blank.txt"
    blank_file.write_text("   \n\n\t   ", encoding="utf-8")

    with pytest.raises(ValueError, match="no readable text"):
        ingest_document(blank_file)


def test_ingest_unsupported_file_extension(tmp_path: Path):
    """Verify that unsupported extensions (e.g., .docx, .png, .csv) are rejected."""
    doc_file = tmp_path / "research.docx"
    doc_file.write_text("Sample docx content", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest_document(doc_file)


def test_ingest_corrupted_pdf(tmp_path: Path):
    """Verify that an invalid or corrupted PDF file raises a clear error."""
    corrupted_pdf = tmp_path / "corrupt.pdf"
    # Write corrupt non-PDF byte stream
    corrupted_pdf.write_bytes(b"%PDF-1.4\nInvalid non-conforming content that cannot parse\n%%EOF")

    with pytest.raises(ValueError, match="Failed to open or invalid PDF"):
        ingest_document(corrupted_pdf)


def test_ingest_nonexistent_file(tmp_path: Path):
    """Verify that querying a missing path raises FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError, match="File does not exist"):
        ingest_document(missing_file)
