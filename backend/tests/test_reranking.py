"""
Tests for Cross-Encoder Reranking — ContextIQ (Milestone 8 follow-up)

Coverage:
  1. CrossEncoderReranker scoring, reordering, top_k, metadata preservation,
     and validation using a mocked cross-encoder model.
  2. Optional reranking integration in Retriever (candidate pool + top_k).
  3. Reranking experiment script: full grid, comparison deltas, table output,
     JSON saving, retrieval-only mode, and mocked LLM generation/judge.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.embeddings import SearchResult
from app.generation import UNKNOWN_ANSWER
from app.reranking import CrossEncoderReranker, rerank_results
from app.retrieval import Retriever, retrieve_relevant_chunks
from run_reranking_experiment import (
    build_comparison,
    format_table,
    print_summary,
    run_reranking_experiment,
    select_best_setting,
)


# ============================================================================
# Helpers / mocks
# ============================================================================

def make_result(
    chunk_id: str,
    text: str,
    score: float = 0.5,
    source_document: str = "doc.txt",
    page_number: int = 1,
    metadata=None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        source_document=source_document,
        page_number=page_number,
        score=score,
        metadata=dict(metadata or {"source": source_document, "page": page_number}),
    )


class FakeCrossEncoder:
    """Scores passages by keyword; records the pairs it was asked to score."""

    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        self.pairs = list(pairs)
        return np.array([
            5.0 if "good" in passage else -2.0
            for _, passage in pairs
        ])


class StubIndex:
    total_vectors = 3

    def __init__(self):
        self.requested_top_k = None

    def search(self, query_vector, top_k):
        self.requested_top_k = top_k
        results = [
            make_result("doc_p1_c0", "first", score=0.9),
            make_result("doc_p1_c1", "second", score=0.8),
            make_result("doc_p1_c2", "third", score=0.7),
        ]
        return results[:top_k]


class StubEmbedder:
    def embed_query(self, query):
        return np.array([[1.0, 0.0]], dtype=np.float32)


class StubReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, results, top_k=None):
        self.calls.append({
            "query": query,
            "chunk_ids": [r.chunk_id for r in results],
            "top_k": top_k,
        })
        reranked = list(reversed(results))
        return reranked if top_k is None else reranked[:top_k]


class FakeEmbedder:
    """All chunks share one unit vector so FAISS order is deterministic."""

    dimension = 4

    def embed_chunks(self, chunks):
        vectors = np.zeros((len(chunks), self.dimension), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors

    def embed_query(self, query):
        return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)


class ReverseReranker:
    """Reverses FAISS order and records calls (used by script tests)."""

    def __init__(self):
        self.calls = 0

    def rerank(self, query, results, top_k=None):
        self.calls += 1
        reranked = list(reversed(list(results)))
        return reranked if top_k is None else reranked[:top_k]


def make_mock_judge_client() -> MagicMock:
    reply = json.dumps({
        "faithfulness": 0.8,
        "answer_correctness": 0.9,
        "rationale": "Mock judge response.",
    })
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
    )
    return client


def fake_generate(question, chunks):
    if "World Cup" in question:
        return {"answer": UNKNOWN_ANSWER, "citations": [], "grounded": False}
    return {
        "answer": "FAISS is a vector search library used for retrieval.",
        "citations": [],
        "grounded": True,
    }


def write_test_corpus(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    text = (
        "ContextIQ retrieval experiments. FAISS stores dense vectors for semantic "
        "search and returns the closest passages. Text chunking splits pages into "
        "overlapping windows so embeddings stay focused. The default chunk size is "
        "500 characters with a 50 character overlap. Smaller chunks improve precision "
        "while larger chunks preserve more surrounding context. Evaluation compares "
        "chunk sizes and top-k values with Hit@k, Recall@k, MRR, faithfulness, "
        "answer correctness, and negative refusal accuracy. "
    ) * 4
    (documents_dir / "doc.txt").write_text(text, encoding="utf-8")

    dataset_path = tmp_path / "dataset.jsonl"
    rows = [
        {
            "query": "What does FAISS store?",
            "relevant_chunk_ids": ["doc.txt_p1_c0"],
            "reference_answer": "FAISS stores dense vectors for semantic search.",
        },
        {
            "query": "What is the default chunk size?",
            "relevant_chunk_ids": ["doc.txt_p1_c1"],
            "reference_answer": "The default chunk size is 500 characters with a 50 character overlap.",
        },
        {
            "query": "Who won the World Cup?",
            "relevant_chunk_ids": [],
            "reference_answer": UNKNOWN_ANSWER,
        },
    ]
    dataset_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return documents_dir, dataset_path


# ============================================================================
# CrossEncoderReranker unit tests
# ============================================================================

def test_score_sends_query_passage_pairs_and_returns_floats():
    fake_model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=fake_model)

    scores = reranker.score("Which passage?", ["good passage", "bad passage"])

    assert scores == [pytest.approx(5.0), pytest.approx(-2.0)]
    assert fake_model.pairs == [
        ("Which passage?", "good passage"),
        ("Which passage?", "bad passage"),
    ]


def test_score_empty_passages_returns_empty_without_calling_model():
    fake_model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=fake_model)

    assert reranker.score("q", []) == []
    assert fake_model.pairs == []


def test_rerank_orders_by_score_preserves_retrieval_score_and_top_k():
    results = [
        make_result("bad", "bad passage", score=0.9),
        make_result("good", "good passage", score=0.2, metadata={"page": 2}),
    ]
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    reranked = reranker.rerank(
        query="Which passage?",
        results=results,
        top_k=1,
    )

    assert len(reranked) == 1
    assert reranked[0].chunk_id == "good"
    assert reranked[0].score == pytest.approx(5.0)
    assert reranked[0].metadata["retrieval_score"] == pytest.approx(0.2)
    assert reranked[0].metadata["page"] == 2
    # Original metadata dict must not be mutated.
    assert "retrieval_score" not in results[1].metadata


def test_rerank_without_top_k_returns_all_sorted():
    results = [
        make_result("bad", "bad passage"),
        make_result("good", "good passage"),
    ]
    reranked = CrossEncoderReranker(model=FakeCrossEncoder()).rerank(
        "q", results
    )

    assert [r.chunk_id for r in reranked] == ["good", "bad"]


def test_rerank_empty_results_returns_empty():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    assert reranker.rerank("q", []) == []


def test_rerank_validation_errors():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    result = make_result("a", "good")

    with pytest.raises(ValueError, match="Query"):
        reranker.score("   ", ["good"])
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("q", [result], top_k=0)
    with pytest.raises(ValueError, match="SearchResult"):
        reranker.rerank("q", [{"chunk_id": "a"}])  # type: ignore


def test_rerank_results_helper_uses_supplied_reranker():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    results = [
        make_result("bad", "bad passage"),
        make_result("good", "good passage"),
    ]
    reranked = rerank_results("q", results, top_k=1, reranker=reranker)

    assert reranked[0].chunk_id == "good"


# ============================================================================
# Retriever reranking integration
# ============================================================================

def test_retriever_without_reranker_requests_only_top_k():
    index = StubIndex()
    retriever = Retriever(index=index, embedder=StubEmbedder(), default_top_k=2)
    results = retriever.retrieve("query", top_k=2)

    assert index.requested_top_k == 2
    assert [r.chunk_id for r in results] == ["doc_p1_c0", "doc_p1_c1"]


def test_retriever_with_reranker_uses_candidate_pool_then_trims():
    index = StubIndex()
    reranker = StubReranker()
    retriever = Retriever(
        index=index,
        embedder=StubEmbedder(),
        default_top_k=2,
        reranker=reranker,
    )
    results = retriever.retrieve("query", top_k=2)

    assert index.requested_top_k == 10  # default candidate pool
    assert reranker.calls == [{
        "query": "query",
        "chunk_ids": ["doc_p1_c0", "doc_p1_c1", "doc_p1_c2"],
        "top_k": 2,
    }]
    assert [r.chunk_id for r in results] == ["doc_p1_c2", "doc_p1_c1"]


def test_retriever_rerank_candidate_k_cannot_be_smaller_than_top_k():
    index = StubIndex()
    retriever = Retriever(
        index=index,
        embedder=StubEmbedder(),
        reranker=StubReranker(),
        rerank_candidate_k=2,
    )
    retriever.retrieve("query", top_k=3)
    assert index.requested_top_k == 3


def test_retriever_rejects_invalid_rerank_candidate_k():
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        Retriever(reranker=StubReranker(), rerank_candidate_k=0)


def test_functional_helper_forwards_reranker():
    index = StubIndex()
    reranker = StubReranker()
    results = retrieve_relevant_chunks(
        "query",
        index=index,
        embedder=StubEmbedder(),
        top_k=1,
        reranker=reranker,
        rerank_candidate_k=3,
    )
    assert index.requested_top_k == 3
    assert results[0].chunk_id == "doc_p1_c2"


# ============================================================================
# Reranking experiment script
# ============================================================================

def make_summary_row(chunk_size=500, top_k=3, rerank=False, score=0.8):
    return {
        "chunk_size": chunk_size,
        "top_k": top_k,
        "rerank": rerank,
        "num_chunks": 10,
        "hit_at_k": score,
        "recall_at_k": score,
        "mrr": score,
        "faithfulness": score,
        "answer_correctness": score,
        "negative_refusal_accuracy": score,
        "judge_mode": "groq",
    }


def test_select_best_setting_prefers_higher_score_then_no_rerank():
    rows = [
        make_summary_row(chunk_size=500, top_k=3, rerank=True, score=0.9),
        make_summary_row(chunk_size=300, top_k=5, rerank=False, score=0.9),
    ]
    best = select_best_setting(rows)

    assert best["chunk_size"] == 300
    assert best["top_k"] == 5
    assert best["rerank"] is False


def test_build_comparison_pairs_rows_and_computes_deltas():
    rows = [
        make_summary_row(chunk_size=500, top_k=3, rerank=False, score=0.8),
        make_summary_row(chunk_size=500, top_k=3, rerank=True, score=0.9),
    ]
    comparison = build_comparison(rows)

    assert len(comparison) == 1
    row = comparison[0]
    assert row["chunk_size"] == 500
    assert row["top_k"] == 3
    assert row["composite_delta"] == pytest.approx(0.1)
    assert row["deltas"]["mrr"] == pytest.approx(0.1)


def test_format_table_shows_rerank_column_and_na_metrics():
    row = make_summary_row(chunk_size=800, top_k=5, rerank=True, score=None)
    row["recall_at_k"] = None
    table = format_table([row])

    assert "rerank" in table
    assert "yes" in table
    assert "n/a" in table


def test_run_reranking_experiment_full_grid_mocks_llm(tmp_path):
    documents_dir, dataset_path = write_test_corpus(tmp_path)
    output_path = tmp_path / "reranking.json"
    judge_client = make_mock_judge_client()
    reranker = ReverseReranker()

    payload = run_reranking_experiment(
        chunk_sizes=[300, 500],
        top_k_values=[3, 5],
        rerank_options=(False, True),
        documents_dir=documents_dir,
        dataset_path=dataset_path,
        output_path=output_path,
        use_llm_judge=True,
        generate_fn=fake_generate,
        judge_client=judge_client,
        embedder=FakeEmbedder(),
        reranker=reranker,
    )

    # 2 chunk sizes x 2 top_k values x 2 rerank options = 8 rows.
    assert len(payload["experiments"]) == 8
    assert payload["config"]["rerank_options"] == [False, True]
    assert payload["config"]["rerank_candidate_k"] == 10
    assert len(payload["comparison"]) == 4

    for entry in payload["experiments"]:
        summary = entry["summary"]
        assert summary["rerank"] is entry["rerank"]
        assert 0.0 <= summary["hit_at_k"] <= 1.0
        assert 0.0 <= summary["recall_at_k"] <= 1.0
        assert 0.0 <= summary["mrr"] <= 1.0
        assert summary["faithfulness"] == pytest.approx(0.8)
        assert summary["answer_correctness"] == pytest.approx(0.9)
        assert entry["results"]["generation"]["judge_mode"] == "groq"

    baseline_entries = [
        e for e in payload["experiments"] if not e["rerank"]
    ]
    reranked_entries = [e for e in payload["experiments"] if e["rerank"]]
    assert len(baseline_entries) == len(reranked_entries) == 4

    # Reverse reranker changes the retrieved order for every query.
    for baseline, reranked in zip(baseline_entries, reranked_entries):
        baseline_ids = [
            row["retrieved_chunk_ids"] for row in baseline["results"]["per_query"]
        ]
        reranked_ids = [
            row["retrieved_chunk_ids"] for row in reranked["results"]["per_query"]
        ]
        assert all(a != b for a, b in zip(baseline_ids, reranked_ids))

    # 8 rows x 3 queries = 24 mocked judge calls; no real LLM calls.
    assert judge_client.chat.completions.create.call_count == 24
    # 4 reranked rows x 3 queries = 12 reranker calls.
    assert reranker.calls == 12

    assert payload["best"]["rerank"] in (True, False)
    assert output_path.exists()
    with open(output_path, "r", encoding="utf-8") as handle:
        assert json.load(handle) == payload


def test_run_reranking_experiment_retrieval_only_skips_generation(tmp_path):
    documents_dir, dataset_path = write_test_corpus(tmp_path)
    output_path = tmp_path / "reranking_retrieval.json"

    payload = run_reranking_experiment(
        chunk_sizes=[500],
        top_k_values=[3],
        rerank_options=(False, True),
        documents_dir=documents_dir,
        dataset_path=dataset_path,
        output_path=output_path,
        skip_generation=True,
        embedder=FakeEmbedder(),
        reranker=ReverseReranker(),
    )

    assert len(payload["experiments"]) == 2
    assert payload["config"]["skip_generation"] is True
    for entry in payload["experiments"]:
        assert entry["results"]["generation"] is None
        assert entry["summary"]["faithfulness"] is None
        assert entry["summary"]["answer_correctness"] is None
        assert entry["summary"]["negative_refusal_accuracy"] is None
        # Retrieval metrics are still numeric.
        assert entry["summary"]["mrr"] is not None


def test_run_reranking_experiment_rejects_empty_rerank_options(tmp_path):
    documents_dir, dataset_path = write_test_corpus(tmp_path)
    with pytest.raises(ValueError, match="rerank_options"):
        run_reranking_experiment(
            chunk_sizes=[500],
            top_k_values=[3],
            rerank_options=(),
            documents_dir=documents_dir,
            dataset_path=dataset_path,
            output_path=tmp_path / "out.json",
            embedder=FakeEmbedder(),
            reranker=ReverseReranker(),
        )


def test_print_summary_shows_table_deltas_and_best(tmp_path, capsys):
    rows = [
        make_summary_row(chunk_size=500, top_k=3, rerank=False, score=0.8),
        make_summary_row(chunk_size=500, top_k=3, rerank=True, score=0.9),
    ]
    payload = {
        "config": {"rerank_model": "fake-model", "rerank_candidate_k": 10},
        "experiments": [{"summary": row} for row in rows],
        "comparison": build_comparison(rows),
        "best": select_best_setting(rows),
    }

    print_summary(payload, tmp_path / "reranking.json")
    output = capsys.readouterr().out

    assert "chunk_size" in output and "rerank" in output
    assert "Reranking improved MRR in 1/1" in output
    assert "composite 0.8000 -> 0.9000" in output
    assert "Best setting: chunk_size=500, top_k=3, rerank=True" in output
    assert "Why:" in output
