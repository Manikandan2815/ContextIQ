"""
Document and Query API Routes — ContextIQ

Endpoints:
    POST /api/ingest    : upload a PDF/TXT, save it, and rebuild the index
    GET  /api/documents : list files in data/documents/ with chunk counts
    POST /api/query     : retrieve chunks, generate a grounded answer, and
                          return only the citations the answer actually uses

Documents are listed from the filesystem (no SQLite). Chunk counts come from
the chunks.json manifest written by build_index.py.
"""

import json
import math
import re
import time
from pathlib import Path

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.generation import generate_answer, get_groq_model
from app.ingestion import SUPPORTED_EXTENSIONS
from app.retrieval import Retriever, validate_top_k
from build_index import build_index


api_bp = Blueprint("api", __name__, url_prefix="/api")

BACKEND_DIR = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = BACKEND_DIR / "data" / "documents"
INDEX_DIR = BACKEND_DIR / "data" / "index"
DEFAULT_TOP_K = 4


def _error(message: str, status_code: int):
    """Return a consistent JSON error response."""
    return jsonify({"status": "error", "message": message}), status_code


def _used_citations(answer: str, citations: list) -> list:
    """Keep only citations whose number appears as [N] in the answer."""
    used_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
    return [cite for cite in citations if cite.get("number") in used_numbers]


def _optional_score(value) -> float | None:
    """Return a finite float similarity score, or None when unavailable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = float(value)
    return score if math.isfinite(score) else None


def _retrieved_chunks(chunks: list) -> list:
    """Describe every retrieved chunk with its rank and similarity score."""
    retrieved = []
    for number, chunk in enumerate(chunks, start=1):
        if isinstance(chunk, dict):
            file_name = chunk.get("file_name") or chunk.get("source_document") or ""
            page = chunk.get("page")
            if page is None:
                page = chunk.get("page_number")
            text = chunk.get("chunk_text") or chunk.get("text") or ""
            chunk_id = chunk.get("chunk_id")
            score = chunk.get("similarity_score", chunk.get("score"))
        else:
            file_name = (
                getattr(chunk, "source_document", None)
                or getattr(chunk, "file_name", None)
                or ""
            )
            page = getattr(chunk, "page_number", None)
            if page is None:
                page = getattr(chunk, "page", None)
            text = (
                getattr(chunk, "text", None)
                or getattr(chunk, "chunk_text", None)
                or (chunk if isinstance(chunk, str) else "")
            )
            chunk_id = getattr(chunk, "chunk_id", None)
            score = getattr(chunk, "score", None)

        page_number = page if isinstance(page, int) and not isinstance(page, bool) else None
        resolved_id = (
            str(chunk_id)
            if chunk_id
            else f"{file_name or 'chunk'}_p{page_number if page_number is not None else 'x'}_c{number - 1}"
        )
        retrieved.append({
            "number": number,
            "rank": number,
            "chunk_id": resolved_id,
            "file_name": str(file_name),
            "page": page_number,
            "similarity_score": _optional_score(score),
            "chunk_text": str(text),
        })
    return retrieved


@api_bp.route("/ingest", methods=["POST"])
def ingest_document():
    """Upload a PDF/TXT file, save it, and rebuild the FAISS index."""
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return _error("No file uploaded. Send a multipart form field named 'file'.", 400)

    # Strip any path components and keep only a safe file name.
    original_name = uploaded.filename.replace("\\", "/").split("/")[-1]
    safe_name = secure_filename(original_name)
    if not safe_name:
        return _error("Invalid file name.", 400)

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return _error(
            f"Unsupported file type '{suffix or '(none)'}'. "
            "Supported formats are: .pdf, .txt",
            400,
        )

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = DOCUMENTS_DIR / safe_name
    uploaded.save(destination)

    try:
        summary = build_index(documents_dir=DOCUMENTS_DIR, index_dir=INDEX_DIR)
    except ValueError as exc:
        # Remove the bad upload so it cannot break future index builds.
        destination.unlink(missing_ok=True)
        return _error(str(exc), 400)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        return _error(f"Failed to rebuild index: {exc}", 500)

    document_info = next(
        (doc for doc in summary["documents"] if doc["filename"] == safe_name),
        None,
    )
    if document_info is None:
        return _error("Index was rebuilt but the uploaded file was not indexed.", 500)

    return jsonify({
        "status": "ok",
        "file_name": document_info["filename"],
        "pages": document_info["pages"],
        "chunk_count": document_info["chunks"],
    })


@api_bp.route("/documents", methods=["GET"])
def list_documents():
    """List supported documents on disk with their chunk counts."""
    # Read chunk counts and page sets from the manifest written by build_index.py.
    include_metadata = request.args.get("include_metadata", "").lower() in {"1", "true", "yes"}
    chunk_counts = {}
    pages_by_document = {}
    manifest_path = INDEX_DIR / "chunks.json"
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            return _error(f"Failed to read chunk manifest: {exc}", 500)

        for chunk in manifest:
            name = chunk.get("source_document")
            if not name:
                continue
            chunk_counts[name] = chunk_counts.get(name, 0) + 1
            page = chunk.get("page_number")
            if isinstance(page, int) and not isinstance(page, bool):
                pages_by_document.setdefault(name, set()).add(page)

    documents = []
    if DOCUMENTS_DIR.exists():
        files = sorted(
            path
            for path in DOCUMENTS_DIR.iterdir()
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for path in files:
            info = {
                "file_name": path.name,
                "chunk_count": chunk_counts.get(path.name, 0),
            }
            if include_metadata:
                pages = pages_by_document.get(path.name)
                info["file_type"] = path.suffix.lower().lstrip(".")
                info["pages"] = len(pages) if pages else None
            documents.append(info)

    return jsonify({"status": "ok", "documents": documents})


@api_bp.route("/query", methods=["POST"])
def query_documents():
    """Retrieve chunks, generate an answer, and return used citations."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("Request body must be a JSON object.", 400)

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return _error("Question must be a non-empty string.", 400)
    question = question.strip()

    try:
        top_k = validate_top_k(payload.get("top_k", DEFAULT_TOP_K))
    except ValueError as exc:
        return _error(str(exc), 400)

    if not (INDEX_DIR / "index.faiss").exists():
        return _error(
            "No index found. Upload a document first with POST /api/ingest.",
            404,
        )

    retrieval_started = time.perf_counter()
    try:
        index = FAISSIndex()
        index.load(INDEX_DIR)
        embedder = EmbeddingGenerator()
        retriever = Retriever(index=index, embedder=embedder, default_top_k=top_k)
        chunks = retriever.retrieve(question, top_k=top_k)
    except Exception as exc:
        return _error(f"Retrieval failed: {exc}", 500)
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

    generation_started = time.perf_counter()
    try:
        result = generate_answer(question, chunks)
    except ValueError as exc:
        # Missing GROQ_API_KEY is a server configuration error.
        status_code = 500 if "GROQ_API_KEY" in str(exc) else 400
        return _error(str(exc), status_code)
    except RuntimeError as exc:
        return _error(str(exc), 502)
    generation_ms = (time.perf_counter() - generation_started) * 1000

    answer = result.get("answer", "")
    citations = _used_citations(answer, result.get("citations", []))

    return jsonify({
        "status": "ok",
        "question": question,
        "answer": answer,
        "grounded": bool(result.get("grounded", False)),
        "citations": citations,
        "retrieved_chunks": _retrieved_chunks(chunks),
        "model": result.get("model") or get_groq_model(),
        "top_k": top_k,
        "retrieval_ms": round(retrieval_ms, 2),
        "generation_ms": round(generation_ms, 2),
    })
