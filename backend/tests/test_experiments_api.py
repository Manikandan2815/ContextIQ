"""
Tests for GET /api/experiments — ContextIQ
"""

import json

import pytest

from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_experiments_returns_normalized_rows(tmp_path, monkeypatch, client):
    path = tmp_path / "experiments.json"
    payload = {
        "experiments": [
            {
                "chunk_size": 300,
                "top_k": 3,
                "summary": {
                    "chunk_size": 300,
                    "top_k": 3,
                    "num_chunks": 31,
                    "hit_at_k": 1.0,
                    "recall_at_k": 0.5,
                    "mrr": 0.9,
                    "faithfulness": 0.8,
                    "answer_correctness": 0.6,
                    "negative_refusal_accuracy": 0.7,
                    "judge_mode": "lexical_fallback",
                    "unused_detail": "drop me",
                },
                "results": {"per_query": [{"query": "ignored"}]},
            },
            {
                "chunk_size": 800,
                "top_k": 5,
                "summary": {
                    "chunk_size": 800,
                    "top_k": 5,
                    "hit_at_k": 1.0,
                    "recall_at_k": 0.9,
                    "mrr": 1.0,
                    "faithfulness": None,
                    "answer_correctness": None,
                    "negative_refusal_accuracy": None,
                    "judge_mode": None,
                },
            },
        ],
        "best": {"chunk_size": 800, "top_k": 5},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("EVALUATION_EXPERIMENTS_PATH", str(path))

    response = client.get("/api/experiments")

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["rows"] == [
        {
            "chunk_size": 300,
            "top_k": 3,
            "num_chunks": 31,
            "hit_at_k": 1.0,
            "recall_at_k": 0.5,
            "mrr": 0.9,
            "faithfulness": 0.8,
            "answer_correctness": 0.6,
            "negative_refusal_accuracy": 0.7,
            "judge_mode": "lexical_fallback",
        },
        {
            "chunk_size": 800,
            "top_k": 5,
            "hit_at_k": 1.0,
            "recall_at_k": 0.9,
            "mrr": 1.0,
            "faithfulness": None,
            "answer_correctness": None,
            "negative_refusal_accuracy": None,
            "judge_mode": None,
        },
    ]


def test_experiments_missing_file_returns_404(tmp_path, monkeypatch, client):
    monkeypatch.setenv("EVALUATION_EXPERIMENTS_PATH", str(tmp_path / "missing.json"))

    response = client.get("/api/experiments")

    assert response.status_code == 404
    data = response.get_json()
    assert data["status"] == "no_results"
    assert "run_experiments.py" in data["message"]


def test_experiments_invalid_json_returns_500(tmp_path, monkeypatch, client):
    path = tmp_path / "experiments.json"
    path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("EVALUATION_EXPERIMENTS_PATH", str(path))

    response = client.get("/api/experiments")

    assert response.status_code == 500
    data = response.get_json()
    assert data["status"] == "error"
    assert "Failed to read experiment results" in data["message"]
