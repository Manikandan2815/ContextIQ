"""
Document Ingestion Module — ContextIQ

This module handles reading and extracting text and metadata from source documents.
Supported formats:
  - PDF (.pdf) via PyMuPDF (fitz) with page-level boundary preservation
  - Text (.txt) with UTF-8 encoding

Key design goals:
  1. Beginner-friendly, modular, and robust.
  2. Preserve page numbers (1-indexed) so downstream RAG generation can cite
     exact pages (e.g., "[Document.pdf, Page 3]").
  3. Validate file existence, supported extensions, non-empty content, and PDF integrity.
  4. Return a clean, typed dataclass structure that converts easily to dict/JSON.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Union
import pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass
class DocumentPage:
    """
    Represents an extracted page from a document.

    Attributes:
        page_number: 1-indexed page number (Page 1, 2, ...).
        text: Extracted plain text for this page.
        char_count: Length of the extracted text in characters.
        metadata: Extra contextual metadata (e.g. source filename, page index).
    """
    page_number: int
    text: str
    char_count: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert page object to standard Python dictionary."""
        return asdict(self)


@dataclass
class IngestedDocument:
    """
    Represents the complete extracted document with preserved page boundaries.

    Attributes:
        filename: Base name of the file (e.g. "report.pdf").
        file_path: Full or relative path to the source file.
        file_type: Normalized file type ("pdf" or "txt").
        total_pages: Total number of extracted pages.
        total_chars: Total number of extracted characters across all pages.
        pages: List of DocumentPage instances.
    """
    filename: str
    file_path: str
    file_type: str
    total_pages: int
    total_chars: int
    pages: List[DocumentPage]

    def to_dict(self) -> Dict[str, Any]:
        """Convert document object and all nested pages to standard Python dictionary."""
        return asdict(self)


def ingest_txt(path: Path) -> IngestedDocument:
    """
    Ingest a plain text (.txt) file using UTF-8 encoding.

    A text file is represented as a single-page document (page_number = 1).

    Args:
        path: Path object pointing to the text file.

    Returns:
        IngestedDocument containing one DocumentPage.

    Raises:
        ValueError: If file is empty or cannot be decoded as valid text.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        # Fallback to utf-8 with replacement or raise descriptive error
        raise ValueError(
            f"Failed to decode '{path.name}' as UTF-8 text: {err}"
        ) from err

    stripped_content = content.strip()
    if not stripped_content:
        raise ValueError(f"File contains no readable text: '{path.name}'")

    page = DocumentPage(
        page_number=1,
        text=content,
        char_count=len(content),
        metadata={
            "source": path.name,
            "page": 1,
            "file_type": "txt",
        },
    )

    return IngestedDocument(
        filename=path.name,
        file_path=str(path.resolve()),
        file_type="txt",
        total_pages=1,
        total_chars=len(content),
        pages=[page],
    )


def ingest_pdf(path: Path) -> IngestedDocument:
    """
    Ingest a PDF (.pdf) file using PyMuPDF (fitz), preserving page boundaries.

    Each physical page in the PDF corresponds to a DocumentPage with 1-indexed
    page numbers.

    Args:
        path: Path object pointing to the PDF file.

    Returns:
        IngestedDocument containing one DocumentPage per page.

    Raises:
        ValueError: If the PDF is corrupted, encrypted, unreadable, or contains no text.
    """
    try:
        doc = pymupdf.open(str(path))
    except Exception as err:
        raise ValueError(
            f"Failed to open or invalid PDF file '{path.name}': {err}"
        ) from err

    with doc:
        # Check if the document is encrypted/password protected
        if doc.is_encrypted:
            raise ValueError(f"Encrypted or password-protected PDFs are not supported: '{path.name}'")

        if doc.page_count == 0:
            raise ValueError(f"PDF contains 0 pages: '{path.name}'")

        pages: List[DocumentPage] = []
        total_chars = 0
        has_any_text = False

        for page_index in range(doc.page_count):
            page_obj = doc[page_index]
            page_num = page_index + 1  # 1-indexed for human readability and citations

            # Extract clean plain text
            page_text = page_obj.get_text("text")
            char_count = len(page_text)
            total_chars += char_count

            if page_text.strip():
                has_any_text = True

            pages.append(
                DocumentPage(
                    page_number=page_num,
                    text=page_text,
                    char_count=char_count,
                    metadata={
                        "source": path.name,
                        "page": page_num,
                        "file_type": "pdf",
                    },
                )
            )

        if not has_any_text:
            raise ValueError(f"PDF contains no extractable text (may be image-only or blank): '{path.name}'")

    return IngestedDocument(
        filename=path.name,
        file_path=str(path.resolve()),
        file_type="pdf",
        total_pages=len(pages),
        total_chars=total_chars,
        pages=pages,
    )


def ingest_document(file_path: Union[str, Path]) -> IngestedDocument:
    """
    High-level entry point to ingest a document (PDF or TXT).

    Validates:
      1. File exists on disk.
      2. Path is a regular file.
      3. File extension is supported (.pdf, .txt).
      4. File size is greater than 0 bytes.

    Args:
        file_path: Path string or Path object to the document.

    Returns:
        IngestedDocument containing page-delimited text and metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If unsupported extension, empty file, or extraction fails.
    """
    path = Path(file_path)

    # 1. Existence check
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: '{file_path}'")

    # 2. Regular file check
    if not path.is_file():
        raise ValueError(f"Path is not a regular file: '{file_path}'")

    # 3. Extension check
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported formats are: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # 4. Zero-byte check
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty (0 bytes): '{path.name}'")

    # 5. Dispatch based on extension
    if suffix == ".txt":
        return ingest_txt(path)
    elif suffix == ".pdf":
        return ingest_pdf(path)
    else:
        # Fallback (should not be reached due to check 3)
        raise ValueError(f"Unhandled file extension: '{suffix}'")
