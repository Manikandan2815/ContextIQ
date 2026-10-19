"""
Tests for Text Chunking Module — ContextIQ

Test Coverage:
  1. A short page produces exactly one chunk.
  2. A long page produces multiple chunks with correct slicing.
  3. Chunk overlap matches the configured overlap parameter character-for-character.
  4. Every chunk preserves its source filename, page number, and stable ID.
  5. Different pages remain strictly separate without text bleed.
  6. Empty or whitespace-only pages are handled gracefully without errors.
  7. Invalid chunk sizes (<= 0) and overlaps (< 0 or >= chunk_size) are rejected.
  8. Type verification enforces use of IngestedDocument data model.
"""

import pytest

from app.ingestion import DocumentPage, IngestedDocument
from app.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_document,
    split_text_into_spans,
    validate_chunking_params,
)


def make_test_document(pages_text: list[str], filename: str = "test_doc.pdf") -> IngestedDocument:
    """Helper to construct a valid IngestedDocument for testing."""
    pages = [
        DocumentPage(
            page_number=idx + 1,
            text=text,
            char_count=len(text),
            metadata={"source": filename, "page": idx + 1, "file_type": "pdf"},
        )
        for idx, text in enumerate(pages_text)
    ]
    total_chars = sum(p.char_count for p in pages)
    return IngestedDocument(
        filename=filename,
        file_path=f"/fake/path/{filename}",
        file_type="pdf",
        total_pages=len(pages),
        total_chars=total_chars,
        pages=pages,
    )


def test_short_page_produces_one_chunk():
    """A page shorter than chunk_size should produce exactly one chunk."""
    short_text = "This is a short paragraph about RAG retrieval architectures."
    assert len(short_text) < DEFAULT_CHUNK_SIZE

    doc = make_test_document([short_text], filename="short.txt")
    chunks = chunk_document(doc, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, TextChunk)
    assert chunk.text == short_text
    assert chunk.char_count == len(short_text)
    assert chunk.page_number == 1
    assert chunk.source_document == "short.txt"
    assert chunk.chunk_id == "short.txt_p1_c0"
    assert chunk.start_char == 0
    assert chunk.end_char == len(short_text)


def test_long_page_produces_multiple_chunks():
    """A page longer than chunk_size should produce multiple overlapping chunks."""
    # 1200 characters of text
    # With chunk_size=500 and overlap=50, step=450:
    # Chunk 0: [0:500]
    # Chunk 1: [450:950]
    # Chunk 2: [900:1200] (length 300)
    base_sentence = "Vector embeddings capture semantic relationships in high-dimensional space. "
    long_text = (base_sentence * 20)[:1200]
    assert len(long_text) == 1200

    doc = make_test_document([long_text], filename="dense.pdf")
    chunks = chunk_document(doc, chunk_size=500, overlap=50)

    assert len(chunks) == 3
    assert chunks[0].char_count == 500
    assert chunks[1].char_count == 500
    assert chunks[2].char_count == 300

    assert chunks[0].chunk_id == "dense.pdf_p1_c0"
    assert chunks[1].chunk_id == "dense.pdf_p1_c1"
    assert chunks[2].chunk_id == "dense.pdf_p1_c2"


def test_chunk_overlap_correctness():
    """Verify that adjacent chunks overlap by exactly the configured character count."""
    text = "0123456789" * 40  # 400 characters
    chunk_size = 100
    overlap = 20
    step = chunk_size - overlap  # 80

    spans = split_text_into_spans(text, chunk_size=chunk_size, overlap=overlap)
    assert len(spans) > 1

    for i in range(len(spans) - 1):
        curr_span = spans[i][2]
        next_span = spans[i + 1][2]

        # The trailing `overlap` characters of current chunk must match
        # the leading `overlap` characters of next chunk
        trailing_overlap = curr_span[-overlap:]
        leading_overlap = next_span[:overlap]
        assert trailing_overlap == leading_overlap, f"Mismatch at boundary {i} -> {i+1}"


def test_every_chunk_preserves_metadata():
    """Verify that all chunks contain full source metadata, page numbers, and stable IDs."""
    text = "Machine learning evaluations require clear benchmarks and gold-standard datasets. " * 10
    doc = make_test_document([text], filename="ai_ethics.pdf")
    chunks = chunk_document(doc, chunk_size=200, overlap=30)

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.source_document == "ai_ethics.pdf"
        assert chunk.page_number == 1
        assert chunk.chunk_id == f"ai_ethics.pdf_p1_c{idx}"
        assert chunk.metadata["source"] == "ai_ethics.pdf"
        assert chunk.metadata["page"] == 1
        assert chunk.metadata["chunk_size_config"] == 200
        assert chunk.metadata["overlap_config"] == 30

        # Verify serialization
        chunk_dict = chunk.to_dict()
        assert isinstance(chunk_dict, dict)
        assert chunk_dict["chunk_id"] == chunk.chunk_id


def test_different_pages_remain_separate():
    """Text from different pages must never be merged into a single chunk."""
    page1_text = "PAGE ONE: Retrieval-Augmented Generation bridges knowledge gaps."
    page2_text = "PAGE TWO: Local embeddings with Sentence Transformers prevent data leaks."

    doc = make_test_document([page1_text, page2_text], filename="multi.pdf")
    chunks = chunk_document(doc, chunk_size=200, overlap=30)

    # Each page is short, so exactly 2 chunks should be produced
    assert len(chunks) == 2

    # Chunk 0 belongs strictly to Page 1
    assert chunks[0].page_number == 1
    assert "PAGE ONE" in chunks[0].text
    assert "PAGE TWO" not in chunks[0].text
    assert chunks[0].chunk_id == "multi.pdf_p1_c0"

    # Chunk 1 belongs strictly to Page 2
    assert chunks[1].page_number == 2
    assert "PAGE TWO" in chunks[1].text
    assert "PAGE ONE" not in chunks[1].text
    assert chunks[1].chunk_id == "multi.pdf_p2_c0"


def test_empty_and_whitespace_pages_handled_consistently():
    """Empty or whitespace-only pages should be cleanly skipped without raising errors."""
    page1 = "Page 1: Valid content."
    page2 = "     \n\n\t\t   "  # whitespace only
    page3 = ""  # empty
    page4 = "Page 4: Final conclusions."

    doc = make_test_document([page1, page2, page3, page4], filename="sparse.pdf")
    chunks = chunk_document(doc, chunk_size=500, overlap=50)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].text == page1

    assert chunks[1].page_number == 4
    assert chunks[1].text == page4


def test_invalid_chunk_parameters_rejected():
    """Verify that invalid chunk_size or overlap parameters raise descriptive ValueErrors."""
    # chunk_size <= 0
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        validate_chunking_params(chunk_size=0, overlap=50)

    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        validate_chunking_params(chunk_size=-100, overlap=50)

    # overlap < 0
    with pytest.raises(ValueError, match="overlap must be a non-negative integer"):
        validate_chunking_params(chunk_size=500, overlap=-10)

    # overlap == chunk_size (would cause infinite loop)
    with pytest.raises(ValueError, match="strictly less than chunk_size"):
        validate_chunking_params(chunk_size=500, overlap=500)

    # overlap > chunk_size
    with pytest.raises(ValueError, match="strictly less than chunk_size"):
        validate_chunking_params(chunk_size=500, overlap=600)


def test_type_error_on_invalid_document_type():
    """Verify chunk_document rejects raw strings or dictionaries."""
    with pytest.raises(TypeError, match="Expected IngestedDocument"):
        # Passing an invalid type
        chunk_document("not a document object")  # type: ignore
