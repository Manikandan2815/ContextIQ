"""
Reranking Package — ContextIQ

Exports:
    - CrossEncoderReranker: Lazy-loading cross-encoder reranker.
    - rerank_results: Convenience function for reranking SearchResult lists.
    - DEFAULT_RERANK_MODEL: Default sentence-transformers cross-encoder model.
"""

from app.reranking.service import (
    DEFAULT_RERANK_MODEL,
    CrossEncoderReranker,
    rerank_results,
)

__all__ = [
    "DEFAULT_RERANK_MODEL",
    "CrossEncoderReranker",
    "rerank_results",
]
