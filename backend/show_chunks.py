"""
Show Chunks — ContextIQ

Reads the chunks.json manifest written by build_index.py and prints each
chunk's ID, source file, page number, and the first 200 characters of text.

Usage (run from the backend directory):
    python show_chunks.py
    python show_chunks.py --file BA_NOTES.pdf
    python show_chunks.py --page 3
    python show_chunks.py --file BA_NOTES.pdf --page 3
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST_PATH = BACKEND_DIR / "data" / "index" / "chunks.json"
PREVIEW_CHARS = 200


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load the chunk manifest list from disk."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Chunk manifest not found: {manifest_path}\n"
            "Build it first from the backend directory: python build_index.py"
        )
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def filter_chunks(
    chunks: List[Dict[str, Any]],
    file_name: str | None = None,
    page_number: int | None = None,
) -> List[Dict[str, Any]]:
    """Keep only chunks matching the optional file name and page number."""
    selected = chunks
    if file_name is not None:
        selected = [c for c in selected if c["source_document"] == file_name]
    if page_number is not None:
        selected = [c for c in selected if c["page_number"] == page_number]
    return selected


def preview_text(text: str, limit: int = PREVIEW_CHARS) -> str:
    """Return the first `limit` characters on one readable line."""
    one_line = " ".join(text.split())
    return one_line[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect indexed chunks from the chunks.json manifest."
    )
    parser.add_argument(
        "--file",
        dest="file_name",
        type=str,
        default=None,
        help="Only show chunks from this source file name (e.g. BA_NOTES.pdf).",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Only show chunks from this 1-based page number.",
    )
    args = parser.parse_args()

    try:
        chunks = load_manifest(DEFAULT_MANIFEST_PATH)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    selected = filter_chunks(chunks, args.file_name, args.page)
    if not selected:
        print("No chunks matched the given filters.")
        if args.file_name is not None:
            available = sorted({c["source_document"] for c in chunks})
            print("Available files: " + ", ".join(available))
        return 1

    for chunk in selected:
        print(f"chunk_id: {chunk['chunk_id']}")
        print(f"  file: {chunk['source_document']}")
        print(f"  page: {chunk['page_number']}")
        print(f"  text: {preview_text(chunk['text'])}")
        print()

    print(f"Showing {len(selected)} of {len(chunks)} chunk(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
