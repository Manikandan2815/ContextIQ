"""
Build FAISS Index — ContextIQ

End-to-end indexing script for the local document collection:

    ingest documents -> chunk pages -> embed chunks -> save FAISS index

Usage (run from the backend directory):
    python build_index.py
    python build_index.py --chunk-size 256 --overlap 25

Outputs written to backend/data/index/:
    - index.faiss   : FAISS IndexFlatIP binary (ignored by git)
    - metadata.json : aligned chunk metadata store (ignored by git)
    - chunks.json   : human-readable chunk manifest with IDs and text
                      (useful for authoring gold evaluation datasets)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_document,
)
from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_document


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DOCUMENTS_DIR = BACKEND_DIR / "data" / "documents"
DEFAULT_INDEX_DIR = BACKEND_DIR / "data" / "index"


def discover_documents(documents_dir: Path) -> List[Path]:
    """Return supported document files in deterministic sorted order."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")

    files = [
        path
        for path in sorted(documents_dir.iterdir())
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise ValueError(
            f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) "
            f"found in: {documents_dir}"
        )
    return files


def collect_chunks(
    documents_dir: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[List[TextChunk], List[Dict[str, Any]]]:
    """
    Ingest and chunk every supported document in a directory.

    Returns:
        (all_chunks, per_document_summary). Useful for experiments that need
        the chunk spans (start_char/end_char) without building an index.
    """
    document_files = discover_documents(documents_dir)
    all_chunks: List[TextChunk] = []
    per_document: List[Dict[str, Any]] = []

    for doc_path in document_files:
        document = ingest_document(doc_path)
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(chunks)
        per_document.append({
            "filename": document.filename,
            "file_type": document.file_type,
            "pages": document.total_pages,
            "chunks": len(chunks),
        })

    return all_chunks, per_document


def build_index(
    documents_dir: Path,
    index_dir: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedder: Optional[EmbeddingGenerator] = None,
) -> Dict[str, Any]:
    """
    Ingest, chunk, embed, and index every supported document in a directory.

    Returns a summary dictionary with counts and the paths written.
    """
    all_chunks, per_document = collect_chunks(
        documents_dir=documents_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    if not all_chunks:
        raise ValueError(
            f"Documents in {documents_dir} produced no text chunks."
        )

    embedder = embedder or EmbeddingGenerator()
    embeddings = embedder.embed_chunks(all_chunks)
    index = FAISSIndex(dimension=embedder.dimension)
    index.add_chunks(all_chunks, embeddings)

    index_dir = Path(index_dir)
    index.save(index_dir)

    # Write a readable chunk manifest for authoring evaluation gold labels
    manifest = [
        {
            "chunk_id": chunk.chunk_id,
            "source_document": chunk.source_document,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "char_count": chunk.char_count,
            "text": chunk.text,
        }
        for chunk in all_chunks
    ]
    manifest_path = index_dir / "chunks.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    return {
        "documents": per_document,
        "total_documents": len(per_document),
        "total_chunks": len(all_chunks),
        "total_vectors": index.total_vectors,
        "dimension": embedder.dimension,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "index_dir": str(index_dir),
        "manifest_path": str(manifest_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the ContextIQ FAISS index from local documents."
    )
    parser.add_argument(
        "--documents-dir",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIR,
        help="Directory containing PDF/TXT source documents.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory where index.faiss and metadata.json are saved.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in characters (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    args = parser.parse_args()

    summary = build_index(
        documents_dir=args.documents_dir,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print(f"Indexed {summary['total_documents']} document(s) into {summary['total_chunks']} chunks")
    print(f"Vectors stored: {summary['total_vectors']} (dimension {summary['dimension']})")
    print(f"Chunk config: size={summary['chunk_size']}, overlap={summary['overlap']}")
    for doc in summary["documents"]:
        print(f"  - {doc['filename']} ({doc['file_type']}, {doc['pages']} page(s), {doc['chunks']} chunks)")
    print(f"Index saved to: {summary['index_dir']}")
    print(f"Chunk manifest: {summary['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
