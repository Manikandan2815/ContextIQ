"""
Tests for Grounded Answer Generation Module — ContextIQ (Milestone 6)

All tests use a mocked Groq client so no real API calls or network access
are needed during automated testing.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.embeddings import SearchResult
from app.generation import (
    DEFAULT_TEMPERATURE,
    SYSTEM_INSTRUCTION,
    UNKNOWN_ANSWER,
    build_prompt,
    generate_answer,
    get_groq_model,
)


def make_search_result(
    chunk_id: str,
    text: str,
    source_document: str = "guide.pdf",
    page_number: int = 1,
    score: float = 0.85,
) -> SearchResult:
    """Create a SearchResult object for testing."""
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        source_document=source_document,
        page_number=page_number,
        score=score,
        metadata={"source": source_document, "page": page_number},
    )


def make_mock_groq_client(reply_text: str) -> MagicMock:
    """Build a mocked Groq client returning the given reply text."""
    mock_client = MagicMock()
    mock_message = SimpleNamespace(content=reply_text)
    mock_choice = SimpleNamespace(message=mock_message)
    mock_response = SimpleNamespace(choices=[mock_choice])
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


def test_build_prompt_includes_labels_and_instruction():
    """Prompt must contain system instruction, [1]/[2] labels, file names, and pages."""
    chunks = [
        make_search_result("c1", "FAISS stores dense vectors for fast search.", "rag.pdf", 2),
        make_search_result("c2", "Sentence Transformers run locally on CPU.", "notes.txt", 1),
    ]

    prompt = build_prompt("How does FAISS work?", chunks)

    assert SYSTEM_INSTRUCTION in prompt
    assert "[1] rag.pdf (Page 2)" in prompt
    assert "FAISS stores dense vectors for fast search." in prompt
    assert "[2] notes.txt (Page 1)" in prompt
    assert "Sentence Transformers run locally on CPU." in prompt
    assert "Question: How does FAISS work?" in prompt


def test_generate_answer_with_mock_groq_client(monkeypatch):
    """generate_answer returns grounded answer, citations, and calls Groq with low temperature."""
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    chunks = [
        make_search_result("c1", "ContextIQ uses FAISS for vector search.", "spec.pdf", 3),
        make_search_result("c2", "Groq provides fast LLM inference.", "spec.pdf", 4),
    ]
    mock_client = make_mock_groq_client(
        "ContextIQ uses FAISS for vector search [1] and Groq for LLM inference [2]."
    )

    result = generate_answer(
        question="What tools does ContextIQ use?",
        chunks=chunks,
        client=mock_client,
    )

    assert result["answer"] == (
        "ContextIQ uses FAISS for vector search [1] and Groq for LLM inference [2]."
    )
    assert result["grounded"] is True
    assert result["citations"] == [
        {
            "number": 1,
            "file_name": "spec.pdf",
            "page": 3,
            "chunk_text": "ContextIQ uses FAISS for vector search.",
        },
        {
            "number": 2,
            "file_name": "spec.pdf",
            "page": 4,
            "chunk_text": "Groq provides fast LLM inference.",
        },
    ]

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "llama-3.1-8b-instant"
    assert call_kwargs["temperature"] == DEFAULT_TEMPERATURE


def test_generate_answer_empty_chunks_skips_llm(monkeypatch):
    """When no chunks are retrieved, return UNKNOWN_ANSWER without calling Groq."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    mock_client = make_mock_groq_client("This should never be called.")

    result = generate_answer(
        question="What is the capital of Mars?",
        chunks=[],
        client=mock_client,
    )

    assert result == {
        "answer": UNKNOWN_ANSWER,
        "citations": [],
        "grounded": False,
    }
    mock_client.chat.completions.create.assert_not_called()


def test_generate_answer_unknown_reply_sets_grounded_false():
    """When the LLM replies with the fallback text, grounded must be False."""
    chunks = [
        make_search_result("c1", "Python 3.12 is used in the backend.", "readme.txt", 1),
    ]
    mock_client = make_mock_groq_client(UNKNOWN_ANSWER)

    result = generate_answer(
        question="Who won the 1998 World Cup?",
        chunks=chunks,
        client=mock_client,
    )

    assert result["answer"] == UNKNOWN_ANSWER
    assert result["grounded"] is False
    assert result["citations"] == []


def test_generate_answer_missing_api_key_raises_clear_error(monkeypatch):
    """Missing GROQ_API_KEY raises a clear ValueError when calling without a mock client."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    chunks = [
        make_search_result("c1", "Some context text.", "doc.txt", 1),
    ]

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        generate_answer(question="What is in the doc?", chunks=chunks)


def test_generate_answer_groq_api_error_raises_clear_error():
    """Groq API failures raise a clear RuntimeError."""
    chunks = [
        make_search_result("c1", "Some context text.", "doc.txt", 1),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = Exception("Network timeout")

    with pytest.raises(RuntimeError, match="Groq API request failed"):
        generate_answer(
            question="What is in the doc?",
            chunks=chunks,
            client=mock_client,
        )


def test_get_groq_model_reads_env(monkeypatch):
    """Model name should be configurable via GROQ_MODEL environment variable."""
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    assert get_groq_model() == "llama-3.3-70b-versatile"
