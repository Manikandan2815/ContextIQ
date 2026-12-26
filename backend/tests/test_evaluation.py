"""
Tests for the Evaluation Module — ContextIQ (Milestone 7)

Coverage:
  1. Dataset loading/validation (comments, blank lines, malformed JSON, schema).
  2. Retrieval metrics: Hit@k, Recall@k, reciprocal rank, MRR, validation.
  3. Lexical generation metrics: token F1, faithfulness, refusal handling.
  4. Groq LLM judge: prompt/response parsing, mocked client, fallback behavior.
  5. Runner: per-query results, aggregate averages, negative handling,
     retrieval-only mode, dependency injection with fakes (no real API/model).
  6. save_results JSON persistence.
  7. GET /api/evaluation route (missing, valid, corrupt results file).

All Groq calls are mocked; no network or real API keys are required.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app import create_app
from app.embeddings import SearchResult
from app.evaluation import (
    EvaluationExample,
    build_judge_prompt,
    evaluate_dataset,
    hit_at_k,
    is_refusal_answer,
    judge_with_groq,
    lexical_faithfulness,
    lexical_generation_scores,
    load_dataset,
    mean_reciprocal_rank,
    parse_judge_response,
    recall_at_k,
    reciprocal_rank,
    save_results,
    score_generation,
    token_f1,
    tokenize,
    validate_example,
)
from app.generation import UNKNOWN_ANSWER


REPO_ROOT = Path(__file__).resolve().parents[2]
# The old sample corpus dataset is kept as sample_test_dataset.jsonl because its
# chunk IDs belong to the sample documents, not the real corpus.
REAL_DATASET_PATH = REPO_ROOT / "evaluation" / "sample_test_dataset.jsonl"


# ============================================================================
# Helpers
# ============================================================================

def make_result(
    chunk_id: str,
    text: str = "Some retrieved context.",
    score: float = 0.8,
    source_document: str = "doc.txt",
    page_number: int = 1,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        source_document=source_document,
        page_number=page_number,
        score=score,
        metadata={"source": source_document, "page": page_number},
    )


class FakeRetriever:
    """Returns preconfigured ranked results per query, truncated to top_k."""

    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    def retrieve(self, query, top_k=None):
        self.calls.append((query, top_k))
        results = list(self.results_by_query.get(query, []))
        if top_k is not None:
            results = results[:top_k]
        return results


def make_mock_judge_client(reply_text: str) -> MagicMock:
    mock_client = MagicMock()
    mock_message = SimpleNamespace(content=reply_text)
    mock_choice = SimpleNamespace(message=mock_message)
    mock_response = SimpleNamespace(choices=[mock_choice])
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


# ============================================================================
# Dataset loading and validation
# ============================================================================

def test_load_dataset_skips_comments_and_blank_lines(tmp_path):
    dataset_file = tmp_path / "dataset.jsonl"
    dataset_file.write_text(
        "\n"
        "# a comment line\n"
        '{"query": "What is RAG?", "relevant_chunk_ids": ["d_p1_c0"], '
        '"reference_answer": "Retrieval-Augmented Generation."}\n'
        "\n"
        '{"query": "Unknown question?", "relevant_chunk_ids": [], '
        '"reference_answer": "I don\'t know based on the provided documents."}\n',
        encoding="utf-8",
    )

    examples = load_dataset(dataset_file)

    assert len(examples) == 2
    assert examples[0].query == "What is RAG?"
    assert examples[0].answerable is True
    assert examples[1].relevant_chunk_ids == []
    assert examples[1].answerable is False


def test_load_dataset_reports_malformed_json_line_number(tmp_path):
    dataset_file = tmp_path / "bad.jsonl"
    dataset_file.write_text(
        '{"query": "ok", "relevant_chunk_ids": [], "reference_answer": "x"}\n'
        "{not valid json}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
        load_dataset(dataset_file)


def test_validate_example_requires_all_fields():
    with pytest.raises(ValueError, match="missing required field"):
        validate_example({"query": "q", "relevant_chunk_ids": []})


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "  ", "relevant_chunk_ids": [], "reference_answer": "a"},
        {"query": "q", "relevant_chunk_ids": "not-a-list", "reference_answer": "a"},
        {"query": "q", "relevant_chunk_ids": [1], "reference_answer": "a"},
        {"query": "q", "relevant_chunk_ids": [], "reference_answer": "  "},
    ],
)
def test_validate_example_rejects_invalid_field_values(payload):
    with pytest.raises(ValueError):
        validate_example(payload)


def test_load_dataset_empty_file_raises(tmp_path):
    dataset_file = tmp_path / "empty.jsonl"
    dataset_file.write_text("# only a comment\n\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no examples"):
        load_dataset(dataset_file)


def test_load_dataset_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.jsonl")


def test_project_gold_dataset_is_valid_and_has_negatives():
    examples = load_dataset(REAL_DATASET_PATH)

    assert len(examples) >= 20
    assert sum(1 for ex in examples if not ex.answerable) >= 3
    for example in examples:
        if not example.answerable:
            assert example.reference_answer == UNKNOWN_ANSWER


# ============================================================================
# Retrieval metrics
# ============================================================================

def test_hit_at_k():
    assert hit_at_k(["c2"], ["c1", "c2", "c3"], k=2) == 1.0
    assert hit_at_k(["c2"], ["c1", "c3", "c2"], k=2) == 0.0
    assert hit_at_k(["c2"], ["c1", "c3", "c2"], k=3) == 1.0
    assert hit_at_k([], ["c1", "c2"], k=2) == 0.0


def test_recall_at_k():
    assert recall_at_k(["c1", "c3"], ["c1", "c2", "c3"], k=2) == 0.5
    assert recall_at_k(["c1", "c3"], ["c1", "c2", "c3"], k=3) == 1.0
    assert recall_at_k(["c1"], ["c2", "c3"], k=2) == 0.0
    assert recall_at_k([], ["c1"], k=1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["c1"], ["c1", "c2"]) == 1.0
    assert reciprocal_rank(["c2"], ["c1", "c2"]) == 0.5
    assert reciprocal_rank(["c3"], ["c1", "c2", "c3"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["c9"], ["c1", "c2"]) == 0.0
    assert reciprocal_rank([], ["c1"]) == 0.0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean_reciprocal_rank([]) == 0.0


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5])
def test_retrieval_metrics_reject_invalid_k(bad_k):
    with pytest.raises(ValueError, match="positive integer"):
        hit_at_k(["c1"], ["c1"], bad_k)
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["c1"], ["c1"], bad_k)


# ============================================================================
# Lexical generation metrics
# ============================================================================

def test_tokenize_and_token_f1():
    assert tokenize("Hello, World! 2026") == ["hello", "world", "2026"]
    assert token_f1("blue cat", "blue cat") == 1.0
    assert token_f1("blue cat", "green dog") == 0.0
    assert token_f1("blue cat", "blue dog") == pytest.approx(0.5)
    assert token_f1("", "") == 1.0
    assert token_f1("blue", "") == 0.0


def test_lexical_faithfulness():
    context = ["FAISS stores dense vectors and searches them quickly."]
    assert lexical_faithfulness("FAISS stores dense vectors.", context) == 1.0
    assert lexical_faithfulness("FAISS stores purple vectors.", context) == pytest.approx(3 / 4)
    assert lexical_faithfulness("", context) == 0.0


def test_refusal_answer_is_treated_as_faithful():
    assert is_refusal_answer(UNKNOWN_ANSWER)
    assert is_refusal_answer("i don't know based on the provided documents")
    assert not is_refusal_answer("FAISS stores vectors.")
    assert lexical_faithfulness(UNKNOWN_ANSWER, ["unrelated context"]) == 1.0


# ============================================================================
# LLM judge (Groq, mocked)
# ============================================================================

def test_build_judge_prompt_contains_all_inputs():
    prompt = build_judge_prompt(
        question="What is FAISS?",
        answer="A vector search library.",
        reference_answer="FAISS is a similarity search library.",
        context_texts=["FAISS performs vector search.", "Groq runs LLMs."],
    )
    assert "What is FAISS?" in prompt
    assert "A vector search library." in prompt
    assert "FAISS is a similarity search library." in prompt
    assert "[1] FAISS performs vector search." in prompt
    assert "[2] Groq runs LLMs." in prompt


def test_parse_judge_response_accepts_plain_and_fenced_json():
    payload = {"faithfulness": 0.9, "answer_correctness": 0.75, "rationale": "ok"}
    parsed = parse_judge_response(json.dumps(payload))
    assert parsed["faithfulness"] == 0.9
    assert parsed["answer_correctness"] == 0.75
    assert parsed["rationale"] == "ok"

    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_judge_response(fenced)["faithfulness"] == 0.9


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        '{"faithfulness": 0.5}',
        '{"faithfulness": "high", "answer_correctness": 0.5}',
        '{"faithfulness": 1.5, "answer_correctness": 0.5}',
    ],
)
def test_parse_judge_response_rejects_invalid_output(raw):
    with pytest.raises(ValueError):
        parse_judge_response(raw)


def test_judge_with_groq_uses_temperature_zero_and_mock_client():
    reply = json.dumps({
        "faithfulness": 0.85,
        "answer_correctness": 0.7,
        "rationale": "Mostly supported.",
    })
    client = make_mock_judge_client(reply)

    scores = judge_with_groq(
        question="What is FAISS?",
        answer="FAISS searches vectors.",
        reference_answer="FAISS is a vector index.",
        context_texts=["FAISS searches dense vectors."],
        client=client,
        model="test-judge-model",
    )

    assert scores["faithfulness"] == 0.85
    assert scores["answer_correctness"] == 0.7
    assert scores["judge"] == "groq"
    assert scores["judge_model"] == "test-judge-model"

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "test-judge-model"
    assert call_kwargs["temperature"] == 0.0


def test_score_generation_lexical_only_skips_judge():
    scores = score_generation(
        question="q",
        answer="blue cat",
        reference_answer="blue dog",
        context_texts=["blue cat"],
        use_llm_judge=False,
    )
    assert scores["judge"] == "lexical_fallback"
    assert scores["answer_correctness"] == pytest.approx(0.5)
    assert "judge_error" not in scores


def test_score_generation_falls_back_when_judge_fails():
    failing_client = MagicMock()
    failing_client.chat.completions.create.side_effect = Exception("offline")

    scores = score_generation(
        question="q",
        answer="blue cat",
        reference_answer="blue cat",
        context_texts=["blue cat"],
        client=failing_client,
        use_llm_judge=True,
    )

    assert scores["judge"] == "lexical_fallback"
    assert scores["answer_correctness"] == 1.0
    assert "offline" in scores["judge_error"]


# ============================================================================
# Runner
# ============================================================================

def _make_examples():
    return [
        EvaluationExample(
            query="q1",
            relevant_chunk_ids=["c1"],
            reference_answer="FAISS uses vectors.",
        ),
        EvaluationExample(
            query="q2",
            relevant_chunk_ids=["c2", "c3"],
            reference_answer="FAISS stores dense vectors quickly.",
        ),
        EvaluationExample(
            query="q3",
            relevant_chunk_ids=[],
            reference_answer=UNKNOWN_ANSWER,
        ),
    ]


def _make_retriever():
    return FakeRetriever({
        "q1": [
            make_result("c1", "FAISS uses dense vectors for search.", score=0.9),
            make_result("c4", "Unrelated passage.", score=0.4),
        ],
        "q2": [
            make_result("c1", "FAISS uses dense vectors for search.", score=0.8),
            make_result("c2", "FAISS stores dense vectors quickly.", score=0.7),
        ],
        "q3": [
            make_result("c4", "Unrelated passage.", score=0.3),
        ],
    })


def _fake_generate(question, chunks):
    if question == "q3":
        return {"answer": UNKNOWN_ANSWER, "citations": [], "grounded": False}
    answer = "FAISS uses dense vectors for search."
    return {
        "answer": answer,
        "citations": [{"number": 1, "file_name": "doc.txt", "page": 1, "chunk_text": "..."}],
        "grounded": True,
    }


def test_evaluate_dataset_retrieval_only_skips_generation():
    retriever = _make_retriever()

    def fail_if_called(question, chunks):
        raise AssertionError("generate_fn should not be called in skip_generation mode")

    results = evaluate_dataset(
        examples=_make_examples(),
        retriever=retriever,
        top_k=2,
        generate_fn=fail_if_called,
        skip_generation=True,
    )

    assert results["config"]["num_examples"] == 3
    assert results["config"]["num_answerable"] == 2
    assert results["config"]["num_unanswerable"] == 1
    assert results["generation"] is None

    assert results["retrieval"]["hit_at_k"] == 1.0
    assert results["retrieval"]["recall_at_k"] == pytest.approx(0.75)
    assert results["retrieval"]["mrr"] == pytest.approx(0.75)

    # top_k is passed through to the retriever
    assert all(k == 2 for _, k in retriever.calls)

    # unanswerable row has no retrieval scores and is excluded from averages
    negative_row = results["per_query"][2]
    assert negative_row["answerable"] is False
    assert negative_row["retrieval"]["hit_at_k"] is None
    assert negative_row["generation"] is None


def test_evaluate_dataset_with_lexical_generation():
    results = evaluate_dataset(
        examples=_make_examples(),
        retriever=_make_retriever(),
        top_k=2,
        generate_fn=_fake_generate,
        use_llm_judge=False,
    )

    generation = results["generation"]
    assert generation is not None
    assert generation["judge_mode"] == "lexical_fallback"
    assert generation["negative_refusal_accuracy"] == 1.0
    assert 0.0 <= generation["faithfulness"] <= 1.0
    assert 0.0 <= generation["answer_correctness"] <= 1.0

    first = results["per_query"][0]
    assert first["retrieved_chunk_ids"] == ["c1", "c4"]
    assert first["retrieved"][0]["rank"] == 1
    assert first["retrieved"][0]["chunk_id"] == "c1"
    assert first["generation"]["grounded"] is True
    assert "correct_refusal" not in first["generation"]

    negative_generation = results["per_query"][2]["generation"]
    assert negative_generation["grounded"] is False
    assert negative_generation["correct_refusal"] is True


def test_evaluate_dataset_with_mock_llm_judge():
    reply = json.dumps({
        "faithfulness": 0.9,
        "answer_correctness": 0.8,
        "rationale": "Good.",
    })
    client = make_mock_judge_client(reply)

    results = evaluate_dataset(
        examples=_make_examples(),
        retriever=_make_retriever(),
        top_k=2,
        generate_fn=_fake_generate,
        use_llm_judge=True,
        judge_client=client,
    )

    generation = results["generation"]
    assert generation["judge_mode"] == "groq"
    assert generation["faithfulness"] == pytest.approx(0.9)
    assert generation["answer_correctness"] == pytest.approx(0.8)
    assert client.chat.completions.create.call_count == 3


def test_evaluate_dataset_empty_examples_raises():
    with pytest.raises(ValueError, match="No evaluation examples"):
        evaluate_dataset(examples=[], retriever=_make_retriever())


def test_save_results_writes_json(tmp_path):
    results = {"config": {"top_k": 4}, "retrieval": {"mrr": 0.5}}
    output_path = tmp_path / "nested" / "metrics.json"

    written = save_results(results, output_path)

    assert written == output_path
    assert output_path.exists()
    with open(output_path, "r", encoding="utf-8") as handle:
        assert json.load(handle) == results


# ============================================================================
# GET /api/evaluation route
# ============================================================================

def test_evaluation_route_returns_404_when_no_results(tmp_path, monkeypatch):
    results_path = tmp_path / "missing.json"
    monkeypatch.setenv("EVALUATION_RESULTS_PATH", str(results_path))

    app = create_app()
    client = app.test_client()
    response = client.get("/api/evaluation")

    assert response.status_code == 404
    data = response.get_json()
    assert data["status"] == "no_results"


def test_evaluation_route_returns_saved_results(tmp_path, monkeypatch):
    results_path = tmp_path / "metrics.json"
    payload = {
        "config": {"top_k": 4, "num_examples": 23},
        "retrieval": {"hit_at_k": 0.9, "recall_at_k": 0.8, "mrr": 0.85},
        "generation": None,
    }
    results_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("EVALUATION_RESULTS_PATH", str(results_path))

    app = create_app()
    client = app.test_client()
    response = client.get("/api/evaluation")

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["results"] == payload


def test_evaluation_route_handles_corrupt_results_file(tmp_path, monkeypatch):
    results_path = tmp_path / "metrics.json"
    results_path.write_text("{broken json", encoding="utf-8")
    monkeypatch.setenv("EVALUATION_RESULTS_PATH", str(results_path))

    app = create_app()
    client = app.test_client()
    response = client.get("/api/evaluation")

    assert response.status_code == 500
    assert response.get_json()["status"] == "error"
