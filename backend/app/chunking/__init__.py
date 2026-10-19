"""
Text Chunking Package — ContextIQ

Exports:
    - TextChunk: Dataclass representing a text chunk with page metadata.
    - chunk_document: Chunks an IngestedDocument preserving page boundaries.
    - split_text_into_spans: Utility function for sliding window text splitting.
    - validate_chunking_params: Validates chunk_size and overlap integrity.
    - DEFAULT_CHUNK_SIZE: Default chunk size (500 chars).
    - DEFAULT_CHUNK_OVERLAP: Default chunk overlap (50 chars).
"""

from app.chunking.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_document,
    split_text_into_spans,
    validate_chunking_params,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "TextChunk",
    "chunk_document",
    "split_text_into_spans",
    "validate_chunking_params",
]
