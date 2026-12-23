"""
LLM Generation Package — ContextIQ

Exposes prompt building and grounded answer generation using Groq.
"""

from app.generation.service import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_TEMPERATURE,
    SYSTEM_INSTRUCTION,
    UNKNOWN_ANSWER,
    build_citations,
    build_prompt,
    generate_answer,
    get_groq_client,
    get_groq_model,
)

__all__ = [
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_TEMPERATURE",
    "SYSTEM_INSTRUCTION",
    "UNKNOWN_ANSWER",
    "build_citations",
    "build_prompt",
    "generate_answer",
    "get_groq_client",
    "get_groq_model",
]
