"""
Document Ingestion Package — ContextIQ

Exports:
    - ingest_document: Universal loader for supported files (.pdf, .txt).
    - IngestedDocument: Container dataclass for complete extracted document.
    - DocumentPage: Container dataclass for page-level text and metadata.
    - SUPPORTED_EXTENSIONS: Set of allowed file extensions.
"""

from app.ingestion.loader import (
    DocumentPage,
    IngestedDocument,
    SUPPORTED_EXTENSIONS,
    ingest_document,
)

__all__ = [
    "DocumentPage",
    "IngestedDocument",
    "SUPPORTED_EXTENSIONS",
    "ingest_document",
]
