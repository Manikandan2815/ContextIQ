"""
Semantic Retrieval Package — ContextIQ

Exports:
    - Retriever: Core retrieval coordinator class.
    - retrieve_relevant_chunks: Convenience function for top-k retrieval.
    - DEFAULT_TOP_K: Default number of passages retrieved (4).
    - DEFAULT_RERANK_CANDIDATE_K: Candidate pool size when reranking (10).
    - validate_query: Query string validator.
    - validate_top_k: Top-k integer validator.
"""

from app.retrieval.service import (
    DEFAULT_RERANK_CANDIDATE_K,
    DEFAULT_TOP_K,
    Retriever,
    retrieve_relevant_chunks,
    validate_query,
    validate_top_k,
)

__all__ = [
    "DEFAULT_RERANK_CANDIDATE_K",
    "DEFAULT_TOP_K",
    "Retriever",
    "retrieve_relevant_chunks",
    "validate_query",
    "validate_top_k",
]
