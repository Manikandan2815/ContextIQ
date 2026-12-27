"""
Tests for the Document and Query API Routes — ContextIQ

All model, index, and Groq calls are mocked so tests are fast and offline.
"""

import io
import json

import pytest

from app import create_app
from app.routes import api as api_routes


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


# ============================================================================
# POST /api/ingest
# ============================================================================

def test_ingest_saves_file_and_returns_counts(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    index_dir = tmp_path / "index"
    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    build_calls = {}

    def fake_build_index(documents_dir, index_dir):
        build_calls["documents_dir"] = documents_dir
        build_calls["index_dir"] = index_dir
        return {
            "documents": [
                {"filename": "notes.txt", "pages": 1, "chunks": 3},
            ]
        }

    monkeypatch.setattr(api_routes, "build_index", fake_build_index)

    response = client.post(
        "/api/ingest",
        data={"file": (io.BytesIO(b"Hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok",
        "file_name": "notes.txt",
        "pages": 1,
        "chunk_count": 3,
    }
    assert (documents_dir / "notes.txt").read_bytes() == b"Hello world"
    assert build_calls == {
        "documents_dir": documents_dir,
        "index_dir": index_dir,
    }


def test_ingest_rejects_wrong_file_type(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", tmp_path / "index")

    called = {"build": False}

    def fake_build_index(**kwargs):
        called["build"] = True
        return {"documents": []}

    monkeypatch.setattr(api_routes, "build_index", fake_build_index)

    response = client.post(
        "/api/ingest",
        data={"file": (io.BytesIO(b"bad"), "script.exe")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.get_json()["message"]
    assert called["build"] is False
    assert not (documents_dir / "script.exe").exists()


def test_ingest_rejects_missing_file(client):
    response = client.post("/api/ingest", data={}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "No file uploaded" in response.get_json()["message"]


def test_ingest_removes_bad_upload_when_index_build_fails(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", tmp_path / "index")

    def failing_build_index(documents_dir, index_dir):
        raise ValueError("File contains no readable text")

    monkeypatch.setattr(api_routes, "build_index", failing_build_index)

    response = client.post(
        "/api/ingest",
        data={"file": (io.BytesIO(b"   "), "blank.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "no readable text" in response.get_json()["message"]
    assert not (documents_dir / "blank.txt").exists()


# ============================================================================
# GET /api/documents
# ============================================================================

def test_documents_lists_files_with_chunk_counts(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    index_dir = tmp_path / "index"
    documents_dir.mkdir()
    index_dir.mkdir()

    (documents_dir / "a.pdf").write_bytes(b"pdf")
    (documents_dir / "b.txt").write_text("text", encoding="utf-8")
    (documents_dir / ".hidden.txt").write_text("hidden", encoding="utf-8")
    (documents_dir / "ignore.md").write_text("ignore", encoding="utf-8")

    manifest = [
        {"source_document": "a.pdf"},
        {"source_document": "a.pdf"},
        {"source_document": "b.txt"},
        {"source_document": "deleted.pdf"},
    ]
    (index_dir / "chunks.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    response = client.get("/api/documents")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok",
        "documents": [
            {"file_name": "a.pdf", "chunk_count": 2},
            {"file_name": "b.txt", "chunk_count": 1},
        ],
    }


def test_documents_returns_zero_chunks_without_manifest(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "new.txt").write_text("text", encoding="utf-8")

    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", tmp_path / "missing_index")

    response = client.get("/api/documents")

    assert response.status_code == 200
    assert response.get_json()["documents"] == [
        {"file_name": "new.txt", "chunk_count": 0}
    ]


# ============================================================================
# POST /api/query
# ============================================================================

def test_query_returns_answer_and_only_used_citations(tmp_path, monkeypatch, client):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "index.faiss").write_bytes(b"fake index")
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    class FakeIndex:
        def load(self, path):
            self.loaded_from = path

    class FakeEmbedder:
        pass

    class FakeRetriever:
        calls = {}

        def __init__(self, index=None, embedder=None, default_top_k=4):
            FakeRetriever.calls["default_top_k"] = default_top_k

        def retrieve(self, question, top_k=None):
            FakeRetriever.calls["question"] = question
            FakeRetriever.calls["top_k"] = top_k
            return ["chunk-1"]

    def fake_generate_answer(question, chunks):
        FakeRetriever.calls["chunks"] = chunks
        return {
            "answer": "Only the second source is used [2].",
            "grounded": True,
            "citations": [
                {"number": 1, "file_name": "a.pdf", "page": 1, "chunk_text": "one"},
                {"number": 2, "file_name": "a.pdf", "page": 2, "chunk_text": "two"},
            ],
        }

    monkeypatch.setattr(api_routes, "FAISSIndex", FakeIndex)
    monkeypatch.setattr(api_routes, "EmbeddingGenerator", FakeEmbedder)
    monkeypatch.setattr(api_routes, "Retriever", FakeRetriever)
    monkeypatch.setattr(api_routes, "generate_answer", fake_generate_answer)

    response = client.post(
        "/api/query",
        json={"question": "What is X?", "top_k": 3},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["answer"] == "Only the second source is used [2]."
    assert data["grounded"] is True
    assert data["citations"] == [
        {"number": 2, "file_name": "a.pdf", "page": 2, "chunk_text": "two"}
    ]
    assert FakeRetriever.calls == {
        "default_top_k": 3,
        "question": "What is X?",
        "top_k": 3,
        "chunks": ["chunk-1"],
    }


def test_query_rejects_empty_question(client):
    response = client.post("/api/query", json={"question": "   "})

    assert response.status_code == 400
    assert "non-empty string" in response.get_json()["message"]


def test_query_rejects_non_json_body(client):
    response = client.post("/api/query", data="not json")

    assert response.status_code == 400
    assert "JSON object" in response.get_json()["message"]


def test_query_rejects_invalid_top_k(client):
    response = client.post("/api/query", json={"question": "What?", "top_k": 0})

    assert response.status_code == 400
    assert "top_k" in response.get_json()["message"]


def test_query_returns_error_when_index_is_missing(tmp_path, monkeypatch, client):
    monkeypatch.setattr(api_routes, "INDEX_DIR", tmp_path / "missing_index")

    response = client.post("/api/query", json={"question": "What is X?"})

    assert response.status_code == 404
    assert "No index found" in response.get_json()["message"]


def test_query_reports_missing_api_key(tmp_path, monkeypatch, client):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "index.faiss").write_bytes(b"fake index")
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    class FakeIndex:
        def load(self, path):
            pass

    class FakeEmbedder:
        pass

    class FakeRetriever:
        def __init__(self, index=None, embedder=None, default_top_k=4):
            pass

        def retrieve(self, question, top_k=None):
            return ["chunk-1"]

    def missing_key_generate(question, chunks):
        raise ValueError("Missing GROQ_API_KEY. Please add a valid Groq API key.")

    monkeypatch.setattr(api_routes, "FAISSIndex", FakeIndex)
    monkeypatch.setattr(api_routes, "EmbeddingGenerator", FakeEmbedder)
    monkeypatch.setattr(api_routes, "Retriever", FakeRetriever)
    monkeypatch.setattr(api_routes, "generate_answer", missing_key_generate)

    response = client.post("/api/query", json={"question": "What is X?"})

    assert response.status_code == 500
    assert "GROQ_API_KEY" in response.get_json()["message"]


def test_query_returns_retrieved_chunks_scores_and_timings(tmp_path, monkeypatch, client):
    from app.embeddings import SearchResult

    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "index.faiss").write_bytes(b"fake index")
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    retrieved = [
        SearchResult(
            chunk_id="notes.pdf_p1_c0",
            text="First passage",
            source_document="notes.pdf",
            page_number=1,
            score=0.91,
            metadata={},
        ),
        SearchResult(
            chunk_id="notes.pdf_p2_c1",
            text="Second passage",
            source_document="notes.pdf",
            page_number=2,
            score=0.72,
            metadata={},
        ),
    ]

    class FakeIndex:
        def load(self, path):
            pass

    class FakeEmbedder:
        pass

    class FakeRetriever:
        def __init__(self, index=None, embedder=None, default_top_k=4):
            pass

        def retrieve(self, question, top_k=None):
            return retrieved

    def fake_generate_answer(question, chunks):
        return {
            "answer": "Use the second source [2].",
            "grounded": True,
            "citations": [
                {"number": 2, "file_name": "notes.pdf", "page": 2, "chunk_text": "Second passage"},
            ],
        }

    monkeypatch.setattr(api_routes, "FAISSIndex", FakeIndex)
    monkeypatch.setattr(api_routes, "EmbeddingGenerator", FakeEmbedder)
    monkeypatch.setattr(api_routes, "Retriever", FakeRetriever)
    monkeypatch.setattr(api_routes, "generate_answer", fake_generate_answer)
    monkeypatch.setattr(api_routes, "get_groq_model", lambda: "test-model")

    response = client.post(
        "/api/query",
        json={"question": "What is X?", "top_k": 2},
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["retrieved_chunks"] == [
        {
            "number": 1,
            "rank": 1,
            "chunk_id": "notes.pdf_p1_c0",
            "file_name": "notes.pdf",
            "page": 1,
            "similarity_score": 0.91,
            "chunk_text": "First passage",
        },
        {
            "number": 2,
            "rank": 2,
            "chunk_id": "notes.pdf_p2_c1",
            "file_name": "notes.pdf",
            "page": 2,
            "similarity_score": 0.72,
            "chunk_text": "Second passage",
        },
    ]
    assert data["citations"] == [
        {"number": 2, "file_name": "notes.pdf", "page": 2, "chunk_text": "Second passage"}
    ]
    assert data["model"] == "test-model"
    assert data["top_k"] == 2
    assert isinstance(data["retrieval_ms"], (int, float))
    assert data["retrieval_ms"] >= 0
    assert isinstance(data["generation_ms"], (int, float))
    assert data["generation_ms"] >= 0


def test_documents_include_metadata_when_requested(tmp_path, monkeypatch, client):
    documents_dir = tmp_path / "documents"
    index_dir = tmp_path / "index"
    documents_dir.mkdir()
    index_dir.mkdir()

    (documents_dir / "report.pdf").write_bytes(b"pdf")
    (documents_dir / "notes.txt").write_text("text", encoding="utf-8")

    manifest = [
        {"source_document": "report.pdf", "page_number": 1},
        {"source_document": "report.pdf", "page_number": 1},
        {"source_document": "report.pdf", "page_number": 3},
    ]
    (index_dir / "chunks.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(api_routes, "DOCUMENTS_DIR", documents_dir)
    monkeypatch.setattr(api_routes, "INDEX_DIR", index_dir)

    response = client.get("/api/documents?include_metadata=1")

    assert response.status_code == 200
    assert response.get_json()["documents"] == [
        {
            "file_name": "notes.txt",
            "chunk_count": 0,
            "file_type": "txt",
            "pages": None,
        },
        {
            "file_name": "report.pdf",
            "chunk_count": 3,
            "file_type": "pdf",
            "pages": 2,
        },
    ]
