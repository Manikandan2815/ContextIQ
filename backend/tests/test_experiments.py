"""
Tests for Parameter Experiments — ContextIQ (Milestone 8)

Coverage:
  1. Gold chunk-ID remapping from baseline chunking to experiment chunking.
  2. Best-setting selection, tie-breaking, and table formatting.
  3. Full chunk_size x top_k grid run with injected fake embedder and mocked
     LLM generation/judge (zero network calls, no real embedding model).
  4. experiments.json output structure.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.chunking import TextChunk
from app.evaluation import EvaluationExample
from app.generation import UNKNOWN_ANSWER
from run_experiments import (
    CHUNK_SIZES,
    TOP_K_VALUES,
    composite_score,
    format_table,
    print_experiments_summary,
    remap_examples_to_chunking,
    run_experiments,
    select_best_setting,
)


# ============================================================================
# Helpers / mocks
# ============================================================================

def make_chunk(
    chunk_id: str,
    start_char: int,
    end_char: int,
    page_number: int = 1,
    source: str = "doc.txt",
    chunk_index: int = 0,
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        text="sample text",
        char_count=end_char - start_char,
        source_document=source,
        page_number=page_number,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=end_char,
        metadata={"source": source, "page": page_number},
    )


class FakeEmbedder:
    """Tiny deterministic embedder so tests never load Sentence Transformers."""

    dimension = 4

    def embed_chunks(self, chunks):
        # All chunks share a unit vector; retrieval order is deterministic.
        vectors = np.zeros((len(chunks), self.dimension), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors

    def embed_query(self, query):
        return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)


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
    """Mock answer generator: refuses the unanswerable question only."""
    if "World Cup" in question:
        return {"answer": UNKNOWN_ANSWER, "citations": [], "grounded": False}
    return {
        "answer": "FAISS is a vector search library used for retrieval.",
        "citations": [],
        "grounded": True,
    }


def write_test_corpus(tmp_path):
    """Write one TXT document long enough to split differently at 300/500/800."""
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
# Chunk ID remapping
# ============================================================================

def test_remap_examples_maps_overlapping_spans_and_keeps_unanswerable():
    baseline = [
        make_chunk("doc.txt_p1_c0", 0, 500, chunk_index=0),
        make_chunk("doc.txt_p1_c1", 450, 950, chunk_index=1),
    ]
    target = [
        make_chunk("doc.txt_p1_c0", 0, 300, chunk_index=0),
        make_chunk("doc.txt_p1_c1", 250, 550, chunk_index=1),
        make_chunk("doc.txt_p1_c2", 500, 800, chunk_index=2),
        make_chunk("doc.txt_p1_c3", 750, 1000, chunk_index=3),
    ]
    examples = [
        EvaluationExample("q0", ["doc.txt_p1_c0"], "a0"),
        EvaluationExample("q1", ["doc.txt_p1_c1"], "a1"),
        EvaluationExample("q-unanswerable", [], UNKNOWN_ANSWER),
    ]

    remapped = remap_examples_to_chunking(examples, baseline, target)

    assert remapped[0].relevant_chunk_ids == ["doc.txt_p1_c0", "doc.txt_p1_c1"]
    assert remapped[1].relevant_chunk_ids == [
        "doc.txt_p1_c1",
        "doc.txt_p1_c2",
        "doc.txt_p1_c3",
    ]
    assert remapped[2].relevant_chunk_ids == []
    assert remapped[0].query == "q0"
    assert remapped[0].reference_answer == "a0"


def test_remap_examples_larger_chunk_size_merges_into_single_target():
    baseline = [make_chunk("doc.txt_p1_c0", 0, 500, chunk_index=0)]
    target = [
        make_chunk("doc.txt_p1_c0", 0, 800, chunk_index=0),
        make_chunk("doc.txt_p1_c1", 750, 1500, chunk_index=1),
    ]
    examples = [EvaluationExample("q0", ["doc.txt_p1_c0"], "a0")]

    remapped = remap_examples_to_chunking(examples, baseline, target)

    assert remapped[0].relevant_chunk_ids == ["doc.txt_p1_c0"]


def test_remap_examples_unknown_gold_chunk_raises():
    examples = [EvaluationExample("q", ["missing_p1_c0"], "a")]

    with pytest.raises(ValueError, match="missing_p1_c0"):
        remap_examples_to_chunking(examples, [], [])


# ============================================================================
# Best setting selection and table formatting
# ============================================================================

def make_summary_row(
    chunk_size=500,
    top_k=3,
    score=0.8,
    negative=1.0,
):
    return {
        "chunk_size": chunk_size,
        "top_k": top_k,
        "num_chunks": 10,
        "hit_at_k": score,
        "recall_at_k": score,
        "mrr": score,
        "faithfulness": score,
        "answer_correctness": score,
        "negative_refusal_accuracy": negative,
        "judge_mode": "groq",
    }


def test_select_best_setting_uses_composite_score():
    rows = [
        make_summary_row(chunk_size=300, top_k=3, score=0.7),
        make_summary_row(chunk_size=500, top_k=5, score=0.9),
        make_summary_row(chunk_size=800, top_k=3, score=0.8),
    ]

    best = select_best_setting(rows)

    assert best["chunk_size"] == 500
    assert best["top_k"] == 5
    assert best["composite_score"] == pytest.approx((5 * 0.9 + 1.0) / 6)
    assert "Highest equal-weight mean" in best["reason"]


def test_select_best_setting_tie_breaks_by_lower_top_k_then_chunk_size():
    tied = [
        make_summary_row(chunk_size=800, top_k=3, score=0.8),
        make_summary_row(chunk_size=500, top_k=5, score=0.8),
        make_summary_row(chunk_size=500, top_k=3, score=0.8),
        make_summary_row(chunk_size=300, top_k=3, score=0.8),
    ]

    best = select_best_setting(tied)

    assert best["chunk_size"] == 300
    assert best["top_k"] == 3


def test_composite_score_ignores_none_metrics():
    row = make_summary_row(score=0.6)
    row["negative_refusal_accuracy"] = None
    # Five metrics at 0.6; None is ignored.
    assert composite_score(row) == pytest.approx(0.6)


def test_format_table_contains_required_columns_and_rows():
    table = format_table([
        make_summary_row(chunk_size=300, top_k=3, score=0.75),
        make_summary_row(chunk_size=800, top_k=5, score=0.5),
    ])

    for column in (
        "chunk_size",
        "top_k",
        "Hit@k",
        "Recall@k",
        "MRR",
        "Faithfulness",
        "Answer correctness",
        "Negative refusal accuracy",
    ):
        assert column in table
    assert "300" in table
    assert "0.7500" in table
    assert "0.5000" in table


# ============================================================================
# Full experiment grid (mocked LLM, fake embedder)
# ============================================================================

def test_run_experiments_full_grid_saves_json_and_mocks_llm(tmp_path):
    documents_dir, dataset_path = write_test_corpus(tmp_path)
    output_path = tmp_path / "experiments.json"
    judge_client = make_mock_judge_client()

    payload = run_experiments(
        chunk_sizes=CHUNK_SIZES,
        top_k_values=TOP_K_VALUES,
        documents_dir=documents_dir,
        dataset_path=dataset_path,
        output_path=output_path,
        use_llm_judge=True,
        generate_fn=fake_generate,
        judge_client=judge_client,
        embedder=FakeEmbedder(),
    )

    # 6 combinations: 3 chunk sizes x 2 top_k values
    assert len(payload["experiments"]) == 6
    assert payload["config"]["chunk_sizes"] == [300, 500, 800]
    assert payload["config"]["top_k_values"] == [3, 5]
    assert payload["config"]["num_examples"] == 3

    pairs = {
        (entry["chunk_size"], entry["top_k"])
        for entry in payload["experiments"]
    }
    assert pairs == {
        (300, 3), (300, 5),
        (500, 3), (500, 5),
        (800, 3), (800, 5),
    }

    metric_keys = {
        "hit_at_k",
        "recall_at_k",
        "mrr",
        "faithfulness",
        "answer_correctness",
        "negative_refusal_accuracy",
    }
    for entry in payload["experiments"]:
        summary = entry["summary"]
        assert metric_keys.issubset(summary.keys())
        for metric in metric_keys:
            assert summary[metric] is not None
            assert 0.0 <= summary[metric] <= 1.0

        # Nested full evaluation results are preserved for every setting.
        results = entry["results"]
        assert results["config"]["top_k"] == entry["top_k"]
        assert len(results["per_query"]) == 3
        assert results["generation"]["judge_mode"] == "groq"
        assert results["generation"]["negative_refusal_accuracy"] == 1.0

        # Mocked judge returns 0.8 faithfulness / 0.9 correctness.
        assert summary["faithfulness"] == pytest.approx(0.8)
        assert summary["answer_correctness"] == pytest.approx(0.9)

    # 6 settings x 3 queries = 18 mocked judge calls; no real LLM calls.
    assert judge_client.chat.completions.create.call_count == 18

    assert payload["best"]["chunk_size"] in CHUNK_SIZES
    assert payload["best"]["top_k"] in TOP_K_VALUES
    assert 0.0 <= payload["best"]["composite_score"] <= 1.0

    # JSON file is written and matches the returned payload.
    assert output_path.exists()
    with open(output_path, "r", encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved == payload


def test_run_experiments_without_llm_judge_uses_lexical_fallback(tmp_path):
    documents_dir, dataset_path = write_test_corpus(tmp_path)
    output_path = tmp_path / "experiments_no_judge.json"

    payload = run_experiments(
        chunk_sizes=[500],
        top_k_values=[3],
        documents_dir=documents_dir,
        dataset_path=dataset_path,
        output_path=output_path,
        use_llm_judge=False,
        generate_fn=fake_generate,
        embedder=FakeEmbedder(),
    )

    summary = payload["experiments"][0]["summary"]
    assert summary["judge_mode"] == "lexical_fallback"
    assert summary["faithfulness"] is not None
    assert summary["answer_correctness"] is not None


def test_print_experiments_summary_shows_table_and_best(tmp_path, capsys):
    payload = {
        "experiments": [
            {"summary": make_summary_row(chunk_size=300, top_k=3, score=0.7)},
            {"summary": make_summary_row(chunk_size=500, top_k=5, score=0.9)},
        ],
        "best": select_best_setting([
            make_summary_row(chunk_size=300, top_k=3, score=0.7),
            make_summary_row(chunk_size=500, top_k=5, score=0.9),
        ]),
    }

    print_experiments_summary(payload, tmp_path / "experiments.json")
    output = capsys.readouterr().out

    assert "chunk_size | top_k" in output
    assert "Best setting: chunk_size=500, top_k=5" in output
    assert "Why:" in output
