"""
Text Chunking Module — ContextIQ

This module transforms ingested documents (from app.ingestion) into smaller,
searchable, and overlapping text chunks ready for vector embeddings.

Key design principles:
  1. Configurable: chunk_size and overlap can be parameterized dynamically for
     evaluation and ablation studies (Milestone 8).
  2. Page boundary preservation: Chunks are generated strictly *within* each
     page. Text from distinct pages is never fused together, ensuring citations
     remain precise.
  3. Stable, human-readable IDs: Each chunk has a deterministic identifier:
     `{filename}_p{page_number}_c{chunk_index}` (e.g. `manual.pdf_p1_c0`).
  4. Robust parameter validation: Rejects non-positive sizes, negative overlaps,
     or overlaps >= chunk_size.
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple
from app.ingestion import DocumentPage, IngestedDocument


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


@dataclass
class TextChunk:
    """
    Represents a single text chunk derived from an ingested document page.

    Attributes:
        chunk_id: Unique, stable identifier (e.g. "report.pdf_p1_c0").
        text: The text content of the chunk.
        char_count: Number of characters in the chunk.
        source_document: Filename of the source document.
        page_number: 1-indexed page number where this text originated.
        chunk_index: 0-indexed position of this chunk within the document.
        start_char: Character start offset within the original page text.
        end_char: Character end offset within the original page text.
        metadata: Extra context (source, page, offsets, chunk parameters).
    """
    chunk_id: str
    text: str
    char_count: int
    source_document: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to standard dictionary for serialization."""
        return asdict(self)


def validate_chunking_params(chunk_size: int, overlap: int) -> None:
    """
    Validate chunk_size and overlap parameters.

    Raises:
        ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(
            f"chunk_size must be a positive integer greater than 0, got: {chunk_size}"
        )
    if not isinstance(overlap, int) or overlap < 0:
        raise ValueError(
            f"overlap must be a non-negative integer (>= 0), got: {overlap}"
        )
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})"
        )


def split_text_into_spans(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Tuple[int, int, str]]:
    """
    Split a raw text string into overlapping character spans using a sliding window.

    Algorithm:
      1. Calculate step size: step = chunk_size - overlap.
      2. Slide window: [start : start + chunk_size].
      3. Advance start by step on each iteration until end of text is reached.

    Args:
        text: Raw string to be chunked.
        chunk_size: Maximum character length of each chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        List of tuples: (start_char_idx, end_char_idx, chunk_text).
    """
    validate_chunking_params(chunk_size, overlap)

    if not text or not text.strip():
        return []

    text_len = len(text)
    step = chunk_size - overlap
    spans: List[Tuple[int, int, str]] = []

    start = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        span_text = text[start:end]

        # Only retain spans that contain readable text (not just whitespace)
        if span_text.strip():
            spans.append((start, end, span_text))

        # If this window reached or exceeded the end of the text, stop
        if end >= text_len:
            break

        start += step

    return spans


def chunk_document(
    document: IngestedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """
    Chunk an IngestedDocument into a list of TextChunk objects.

    Chunks are produced page-by-page. Text across different pages is NEVER
    merged, ensuring that every chunk has an unambiguous, traceable page origin.

    Args:
        document: The IngestedDocument instance produced by app.ingestion.
        chunk_size: Maximum character length of each chunk (default: 500).
        overlap: Number of overlapping characters between adjacent chunks (default: 50).

    Returns:
        List of TextChunk instances representing the entire document.

    Raises:
        ValueError: If chunk parameters are invalid or document has no valid pages.
    """
    validate_chunking_params(chunk_size, overlap)

    if not isinstance(document, IngestedDocument):
        raise TypeError(
            f"Expected IngestedDocument, got {type(document).__name__}"
        )

    all_chunks: List[TextChunk] = []
    global_chunk_idx = 0

    for page in document.pages:
        page_text = page.text
        page_num = page.page_number

        # Skip empty or whitespace-only pages gracefully
        if not page_text or not page_text.strip():
            continue

        spans = split_text_into_spans(page_text, chunk_size=chunk_size, overlap=overlap)

        for page_chunk_idx, (start_char, end_char, chunk_text) in enumerate(spans):
            # Stable chunk identifier: e.g. "sample.pdf_p1_c0"
            chunk_id = f"{document.filename}_p{page_num}_c{page_chunk_idx}"

            chunk = TextChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                char_count=len(chunk_text),
                source_document=document.filename,
                page_number=page_num,
                chunk_index=global_chunk_idx,
                start_char=start_char,
                end_char=end_char,
                metadata={
                    "source": document.filename,
                    "page": page_num,
                    "file_type": document.file_type,
                    "chunk_id": chunk_id,
                    "chunk_index": global_chunk_idx,
                    "page_chunk_index": page_chunk_idx,
                    "start_char": start_char,
                    "end_char": end_char,
                    "chunk_size_config": chunk_size,
                    "overlap_config": overlap,
                },
            )
            all_chunks.append(chunk)
            global_chunk_idx += 1

    return all_chunks
