"""
Grounded Answer Generation Module — ContextIQ (Milestone 6)

This module takes a user question and the top-k retrieved chunks from
Milestone 5, builds a citation-aware prompt, and calls Groq to produce a
grounded answer.

Key design goals (easy to follow and explain):
  1. Strict grounding: Instruct the LLM to answer ONLY from the retrieved text.
  2. Clear citations: Label chunks [1], [2], ... with file name and page number.
  3. Safe fallback: If no chunks are retrieved, return the "I don't know" reply
     without wasting an API call.
  4. Configurable via environment variables: GROQ_API_KEY and GROQ_MODEL.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv
from groq import Groq


# Load backend/.env once at import time without overriding existing env vars
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)
load_dotenv(override=False)


DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_TEMPERATURE = 0.1

UNKNOWN_ANSWER = "I don't know based on the provided documents."

SYSTEM_INSTRUCTION = (
    "Answer ONLY from the context below. "
    "Cite sources using [1], [2]. "
    f"If the answer is not in the context, reply exactly: {UNKNOWN_ANSWER}"
)


def _validate_question(question: str) -> str:
    """Ensure the user question is a non-empty string."""
    if not isinstance(question, str):
        raise ValueError(f"Question must be a string, got {type(question).__name__}.")

    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    return cleaned


def _extract_chunk_info(chunk: Any) -> Dict[str, Any]:
    """
    Read file_name, page, and text from either a SearchResult object or a dict.
    This keeps the generation module flexible and simple to test.
    """
    if isinstance(chunk, dict):
        file_name = chunk.get("file_name") or chunk.get("source_document")
        page = chunk.get("page") if chunk.get("page") is not None else chunk.get("page_number")
        text = chunk.get("chunk_text") or chunk.get("text")
    else:
        file_name = getattr(chunk, "source_document", None) or getattr(chunk, "file_name", None)
        page = getattr(chunk, "page_number", None)
        if page is None:
            page = getattr(chunk, "page", None)
        text = getattr(chunk, "text", None) or getattr(chunk, "chunk_text", None)

    if not file_name or page is None or text is None:
        raise ValueError(
            "Each chunk must include source file name, page number, and text."
        )

    return {
        "file_name": str(file_name),
        "page": int(page),
        "chunk_text": str(text),
    }


def build_citations(chunks: Sequence[Any]) -> List[Dict[str, Any]]:
    """
    Build a numbered list of citation dictionaries from retrieved chunks.
    Numbering starts at [1] so it matches the prompt labels.
    """
    citations: List[Dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        info = _extract_chunk_info(chunk)
        citations.append({
            "number": index,
            "file_name": info["file_name"],
            "page": info["page"],
            "chunk_text": info["chunk_text"],
        })
    return citations


def build_prompt(question: str, chunks: Sequence[Any]) -> str:
    """
    Build the full prompt containing the system instruction, numbered context
    chunks ([1], [2], ...) with file name and page number, and the question.
    """
    cleaned_question = _validate_question(question)

    # Format each chunk with its citation number, file name, and page number
    context_lines: List[str] = []
    for index, chunk in enumerate(chunks, start=1):
        info = _extract_chunk_info(chunk)
        header = f"[{index}] {info['file_name']} (Page {info['page']})"
        context_lines.append(f"{header}\n{info['chunk_text']}")

    context_block = "\n\n".join(context_lines) if context_lines else "(No context provided)"

    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {cleaned_question}"
    )


def get_groq_client() -> Groq:
    """
    Create a Groq API client using GROQ_API_KEY from environment variables.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "Missing GROQ_API_KEY. Please add a valid Groq API key to backend/.env."
        )

    return Groq(api_key=api_key)


def get_groq_model(model: Optional[str] = None) -> str:
    """
    Return the model override if passed, otherwise read GROQ_MODEL from env.
    """
    if model and model.strip():
        return model.strip()

    env_model = os.getenv("GROQ_MODEL", "").strip()
    return env_model if env_model else DEFAULT_GROQ_MODEL


def _is_unknown_answer(answer_text: str) -> bool:
    """
    Check whether the LLM replied with the exact unsupported-question message.
    """
    normalized = answer_text.strip().rstrip(".").lower()
    expected = UNKNOWN_ANSWER.rstrip(".").lower()
    return normalized == expected


def generate_answer(
    question: str,
    chunks: Sequence[Any],
    client: Optional[Any] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Dict[str, Any]:
    """
    Generate a grounded answer with citations for a user question.

    Args:
        question: User's natural language question.
        chunks: List of retrieved chunks (e.g., SearchResult objects).
        client: Optional pre-built Groq client (useful for testing with mocks).
        model: Optional Groq model name override.
        temperature: Sampling temperature (default 0.1 for factual answers).

    Returns:
        dict with keys:
            - "answer": Generated answer text (or fallback message).
            - "citations": List of {number, file_name, page, chunk_text}.
            - "grounded": True if answered from context, False if "I don't know".
    """
    cleaned_question = _validate_question(question)

    # If retrieval found nothing, return the safe fallback without calling Groq
    if not chunks:
        return {
            "answer": UNKNOWN_ANSWER,
            "citations": [],
            "grounded": False,
        }

    prompt = build_prompt(cleaned_question, chunks)
    citations = build_citations(chunks)

    groq_client = client if client is not None else get_groq_client()
    model_name = get_groq_model(model)

    try:
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
    except Exception as exc:
        raise RuntimeError(f"Groq API request failed: {exc}") from exc

    # Extract text safely from the first completion choice
    choices = getattr(response, "choices", None)
    if not choices:
        raise RuntimeError("Groq API returned no completion choices.")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not content or not content.strip():
        raise RuntimeError("Groq API returned an empty answer.")

    answer_text = content.strip()
    grounded = not _is_unknown_answer(answer_text)

    return {
        "answer": answer_text,
        "citations": citations if grounded else [],
        "grounded": grounded,
    }
