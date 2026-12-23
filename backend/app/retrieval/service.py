"""
Semantic Retrieval Service — ContextIQ

This module coordinates semantic search across indexed document passages.
It takes a natural language user question, converts it into a normalized query embedding,
and retrieves the top-k most semantically relevant text chunks from a FAISS vector index.

Key design principles:
  1. Separation of Concerns: Retrieval ONLY finds and ranks relevant passages;
     it does NOT generate answers or hallucinate information (Milestone 6 handles generation).
  2. Flexible top_k: Configurable number of retrieved passages (default: 4), enabling
     controlled retrieval parameter sweeps in Milestone 8.
  3. Graceful Edge Case Handling: Safely handles uninitialized or empty indices without crashing.
  4. Full Provenance: Every returned SearchResult carries its source document, page number,
     chunk ID, text, and cosine similarity score.
"""

from typing import List, Optional
import numpy as np

from app.embeddings import (
    EmbeddingGenerator,
    FAISSIndex,
    SearchResult,
)


DEFAULT_TOP_K = 4

# When a reranker is enabled, FAISS first fetches this many candidates (or
# top_k if larger) and the cross-encoder reorders them down to top_k.
DEFAULT_RERANK_CANDIDATE_K = 10


def validate_query(query: str) -> str:
    """
    Validate that the search query is a non-empty string.

    Args:
        query: User's raw question string.

    Returns:
        str: Cleaned, stripped query string.

    Raises:
        ValueError: If query is not a string or contains only whitespace.
    """
    if not isinstance(query, str):
        raise ValueError(f"Query must be a string, got: {type(query).__name__}")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty or whitespace-only")

    return cleaned


def validate_top_k(top_k: int) -> int:
    """
    Validate that top_k is a positive integer.

    Args:
        top_k: Number of chunks to retrieve.

    Returns:
        int: The validated top_k integer.

    Raises:
        ValueError: If top_k is not an int, is a boolean, or is <= 0.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer greater than 0, got: {top_k}")

    return top_k


class Retriever:
    """
    Coordinates semantic vector search against an in-memory or persisted FAISSIndex.

    Attributes:
        index: The FAISSIndex containing indexed document chunks (or None if empty).
        embedder: EmbeddingGenerator used to encode queries into vectors.
        default_top_k: Default number of top results to return.
    """

    def __init__(
        self,
        index: Optional[FAISSIndex] = None,
        embedder: Optional[EmbeddingGenerator] = None,
        default_top_k: int = DEFAULT_TOP_K,
        reranker: Optional[object] = None,
        rerank_candidate_k: Optional[int] = None,
    ):
        self.index = index
        self.embedder = embedder or EmbeddingGenerator()
        self.default_top_k = validate_top_k(default_top_k)
        self.reranker = reranker
        self.rerank_candidate_k = (
            validate_top_k(rerank_candidate_k)
            if rerank_candidate_k is not None
            else DEFAULT_RERANK_CANDIDATE_K
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Retrieve the top-k most relevant chunks for a question.

        Workflow:
          1. Validate and clean question string.
          2. Check if index exists and has vectors.
          3. Convert question to a normalized vector embedding.
          4. Query FAISS index for nearest neighbors.
          5. Return ranked SearchResult list with metadata and similarity scores.

        Args:
            query: The user's question string.
            top_k: Optional override for the number of results to return.

        Returns:
            List[SearchResult]: Ranked passages sorted by descending similarity score.

        Raises:
            ValueError: If query is empty or top_k is non-positive.
        """
        cleaned_query = validate_query(query)
        effective_top_k = validate_top_k(top_k if top_k is not None else self.default_top_k)

        # Handle uninitialized or empty index gracefully
        if self.index is None or self.index.total_vectors == 0:
            return []

        # Convert question to dense embedding vector (1, dimension)
        query_vector = self.embedder.embed_query(cleaned_query)

        # Search FAISS index. Without a reranker this is a single top-k search.
        # With a reranker, fetch a wider candidate pool first.
        search_k = effective_top_k
        if self.reranker is not None:
            search_k = max(self.rerank_candidate_k, effective_top_k)
        results = self.index.search(query_vector, top_k=search_k)

        if self.reranker is not None and results:
            results = self.reranker.rerank(
                query=cleaned_query,
                results=results,
                top_k=effective_top_k,
            )

        return results


def retrieve_relevant_chunks(
    query: str,
    index: Optional[FAISSIndex],
    embedder: Optional[EmbeddingGenerator] = None,
    top_k: int = DEFAULT_TOP_K,
    reranker: Optional[object] = None,
    rerank_candidate_k: Optional[int] = None,
) -> List[SearchResult]:
    """
    Functional convenience helper to retrieve chunks for a query.

    Args:
        query: User's question string.
        index: Target FAISSIndex (or None).
        embedder: Optional custom EmbeddingGenerator.
        top_k: Number of chunks to retrieve (default: 4).
        reranker: Optional reranker with rerank(query, results, top_k).
        rerank_candidate_k: Optional FAISS candidate pool when reranking.

    Returns:
        List[SearchResult]: Ranked results sorted by descending similarity score.
    """
    retriever = Retriever(
        index=index,
        embedder=embedder,
        default_top_k=top_k,
        reranker=reranker,
        rerank_candidate_k=rerank_candidate_k,
    )
    return retriever.retrieve(query, top_k=top_k)
