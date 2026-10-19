"""
Tests for Semantic Retrieval Module — ContextIQ

This test suite covers Milestone 5 requirements:
  1. Unit tests with mocked deterministic embeddings (fast, zero model overhead):
     - Empty query validation (empty string, whitespace-only, non-string).
     - Invalid top_k validation (0, negative, floats, booleans, strings).
     - Empty or None index handling (returns empty list gracefully).
     - Descending similarity score ordering.
     - Strict top_k limiting.
     - Metadata preservation (chunk_id, source_document, page_number, text, score).
     - Functional helper retrieve_relevant_chunks().
  2. Integration tests with real Sentence Transformers & FAISS:
     - Controlled semantic search: relevant chunk ranks above unrelated topics.
     - Score separation between relevant and irrelevant domain texts.
"""

from typing import List
import numpy as np
import pytest

from app.chunking import TextChunk
from app.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingGenerator,
    FAISSIndex,
    SearchResult,
)
from app.retrieval import (
    DEFAULT_TOP_K,
    Retriever,
    retrieve_relevant_chunks,
    validate_query,
    validate_top_k,
)


# ============================================================================
# Helpers & Mocks for Deterministic Unit Tests
# ============================================================================

def make_chunk(
    chunk_id: str,
    text: str,
    page_number: int = 1,
    filename: str = "doc.txt",
    chunk_index: int = 0,
) -> TextChunk:
    """Helper to construct a TextChunk with valid metadata."""
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        char_count=len(text),
        source_document=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(text),
        metadata={"source": filename, "page": page_number, "test": True},
    )


class MockEmbeddingGenerator:
    """
    Deterministic mock embedding generator for fast unit tests.
    Does not load neural network weights into memory.
    """

    def __init__(self, dimension: int = 4):
        self.dimension = dimension
        # Predefined vector map for deterministic similarity tests
        self._vector_map = {}

    def set_vector(self, text: str, vector: List[float]):
        """Map text to a specific unit-normalized vector."""
        vec = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        self._vector_map[text] = vec

    def embed_query(self, query: str) -> np.ndarray:
        if query in self._vector_map:
            return self._vector_map[query].reshape(1, -1)
        # Fallback deterministic vector
        vec = np.ones((1, self.dimension), dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def embed_chunks(self, chunks: List[TextChunk]) -> np.ndarray:
        vectors = []
        for c in chunks:
            if c.text in self._vector_map:
                vectors.append(self._vector_map[c.text])
            else:
                vec = np.ones(self.dimension, dtype=np.float32)
                vectors.append(vec / np.linalg.norm(vec))
        return np.vstack(vectors).astype(np.float32)


# ============================================================================
# Unit Tests: Validation and Edge Cases (Mocked)
# ============================================================================

class TestValidationAndEdgeCases:
    """Unit tests verifying defensive argument validation and empty-state handling."""

    def test_validate_query_valid(self):
        """Valid queries are stripped and returned."""
        assert validate_query("What is RAG?") == "What is RAG?"
        assert validate_query("   spaced query   \n") == "spaced query"

    def test_validate_query_empty_rejected(self):
        """Empty or whitespace-only queries must raise ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_query("")

        with pytest.raises(ValueError, match="cannot be empty"):
            validate_query("   \t\n  ")

    def test_validate_query_non_string_rejected(self):
        """Non-string inputs must raise ValueError."""
        with pytest.raises(ValueError, match="Query must be a string"):
            validate_query(None)  # type: ignore

        with pytest.raises(ValueError, match="Query must be a string"):
            validate_query(12345)  # type: ignore

    def test_validate_top_k_valid(self):
        """Positive integers are accepted."""
        assert validate_top_k(1) == 1
        assert validate_top_k(4) == 4
        assert validate_top_k(100) == 100

    def test_validate_top_k_invalid_rejected(self):
        """Zero, negative, floats, booleans, and non-ints must raise ValueError."""
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k(0)

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k(-3)

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k(2.5)  # type: ignore

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k("four")  # type: ignore

        # Booleans must also be rejected even though bool is a subclass of int in Python
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k(True)  # type: ignore

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            validate_top_k(False)  # type: ignore

    def test_empty_or_uninitialized_index_returns_empty_list(self):
        """An uninitialized or zero-vector index must return [] without raising an exception."""
        mock_embedder = MockEmbeddingGenerator(dimension=4)

        # 1. Index is None
        retriever_none = Retriever(index=None, embedder=mock_embedder)
        assert retriever_none.retrieve("Any question") == []

        # 2. Index is empty (total_vectors == 0)
        empty_index = FAISSIndex(dimension=4)
        retriever_empty = Retriever(index=empty_index, embedder=mock_embedder)
        assert retriever_empty.retrieve("Any question") == []

        # 3. Functional helper with None index
        assert retrieve_relevant_chunks("Any question", index=None, embedder=mock_embedder) == []


# ============================================================================
# Unit Tests: Ranking, Top-K, and Metadata (Mocked)
# ============================================================================

class TestMockedRetrievalLogic:
    """Unit tests using deterministic vector arithmetic to test ordering and limits."""

    @pytest.fixture
    def mocked_search_setup(self):
        """
        Creates a deterministic 4D vector setup:
          Query:     [1.0, 0.0, 0.0, 0.0]
          Chunk 1:   [0.95, 0.31, 0.0, 0.0]  -> Cosine sim ~0.95 (High)
          Chunk 2:   [0.60, 0.80, 0.0, 0.0]  -> Cosine sim ~0.60 (Medium)
          Chunk 3:   [0.10, 0.99, 0.0, 0.0]  -> Cosine sim ~0.10 (Low)
        """
        mock_embedder = MockEmbeddingGenerator(dimension=4)

        c1 = make_chunk("doc_p1_c0", "High relevance text", page_number=1, filename="handbook.pdf")
        c2 = make_chunk("doc_p1_c1", "Medium relevance text", page_number=1, filename="handbook.pdf")
        c3 = make_chunk("doc_p2_c0", "Low relevance text", page_number=2, filename="handbook.pdf")

        mock_embedder.set_vector("Target Query", [1.0, 0.0, 0.0, 0.0])
        mock_embedder.set_vector(c1.text, [0.95, 0.31, 0.0, 0.0])
        mock_embedder.set_vector(c2.text, [0.60, 0.80, 0.0, 0.0])
        mock_embedder.set_vector(c3.text, [0.10, 0.99, 0.0, 0.0])

        chunks = [c1, c2, c3]
        embeddings = mock_embedder.embed_chunks(chunks)

        index = FAISSIndex(dimension=4)
        index.add_chunks(chunks, embeddings)

        retriever = Retriever(index=index, embedder=mock_embedder, default_top_k=DEFAULT_TOP_K)
        return retriever, chunks

    def test_results_ordered_by_descending_similarity(self, mocked_search_setup):
        """Verify results are sorted by score in descending order."""
        retriever, _ = mocked_search_setup
        results = retriever.retrieve("Target Query", top_k=3)

        assert len(results) == 3
        scores = [r.score for r in results]
        # Must be monotonically decreasing
        assert scores == sorted(scores, reverse=True)
        assert results[0].chunk_id == "doc_p1_c0"
        assert results[1].chunk_id == "doc_p1_c1"
        assert results[2].chunk_id == "doc_p2_c0"

    def test_top_k_limits_result_count(self, mocked_search_setup):
        """Verify top_k parameter strictly caps the returned result list."""
        retriever, _ = mocked_search_setup

        # Request top_k = 1
        results_k1 = retriever.retrieve("Target Query", top_k=1)
        assert len(results_k1) == 1
        assert results_k1[0].chunk_id == "doc_p1_c0"

        # Request top_k = 2
        results_k2 = retriever.retrieve("Target Query", top_k=2)
        assert len(results_k2) == 2

        # Request top_k greater than available items returns all available
        results_k10 = retriever.retrieve("Target Query", top_k=10)
        assert len(results_k10) == 3

    def test_metadata_preservation(self, mocked_search_setup):
        """Verify all chunk metadata remains intact through the retrieval pipeline."""
        retriever, _ = mocked_search_setup
        results = retriever.retrieve("Target Query", top_k=1)

        hit = results[0]
        assert isinstance(hit, SearchResult)
        assert hit.chunk_id == "doc_p1_c0"
        assert hit.source_document == "handbook.pdf"
        assert hit.page_number == 1
        assert hit.text == "High relevance text"
        assert isinstance(hit.score, float)
        assert hit.score > 0.9
        assert hit.metadata.get("test") is True

    def test_functional_retrieve_helper(self, mocked_search_setup):
        """Verify convenience helper retrieve_relevant_chunks works identically."""
        retriever, _ = mocked_search_setup
        results = retrieve_relevant_chunks(
            query="Target Query",
            index=retriever.index,
            embedder=retriever.embedder,
            top_k=2,
        )
        assert len(results) == 2
        assert results[0].chunk_id == "doc_p1_c0"


# ============================================================================
# Integration Tests: Real Sentence Transformers & FAISS Index
# ============================================================================

class TestRealModelSemanticRetrieval:
    """
    End-to-end integration tests using the actual sentence-transformers/all-MiniLM-L6-v2
    model and real FAISS index.
    """

    @pytest.fixture(scope="class")
    def real_embedder(self):
        """Shared real EmbeddingGenerator to avoid re-initializing weights per test."""
        return EmbeddingGenerator()

    @pytest.fixture(scope="class")
    def indexed_corpus(self, real_embedder: EmbeddingGenerator):
        """
        Builds a controlled multi-domain document index:
          - Chunk A: Machine Learning / RAG retrieval
          - Chunk B: Marine Biology (Coral Reefs)
          - Chunk C: Italian Culinary Recipes
        """
        chunk_ml = make_chunk(
            chunk_id="architecture_p3_c1",
            text="In Retrieval-Augmented Generation, the retrieval module converts user questions "
                 "into dense query embeddings and fetches top-k passages from a FAISS vector index.",
            page_number=3,
            filename="rag_architecture.pdf",
        )
        chunk_bio = make_chunk(
            chunk_id="nature_p1_c0",
            text="The Great Barrier Reef hosts thousands of marine species and represents the largest "
                 "living coral reef structure on planet Earth.",
            page_number=1,
            filename="marine_biology.txt",
        )
        chunk_food = make_chunk(
            chunk_id="cooking_p5_c2",
            text="Traditional Neapolitan pizza dough requires flour, water, salt, and fresh yeast, "
                 "fermented for at least twenty-four hours before baking.",
            page_number=5,
            filename="italian_cooking.pdf",
        )

        chunks = [chunk_ml, chunk_bio, chunk_food]
        embeddings = real_embedder.embed_chunks(chunks)

        index = FAISSIndex(dimension=real_embedder.dimension)
        index.add_chunks(chunks, embeddings)

        return index, real_embedder

    def test_controlled_semantic_retrieval_ranking(self, indexed_corpus):
        """
        Verify that a question about RAG embeddings and FAISS retrieves the ML chunk as #1
        with a significantly higher similarity score than marine biology or cooking.
        """
        index, embedder = indexed_corpus
        retriever = Retriever(index=index, embedder=embedder, default_top_k=DEFAULT_TOP_K)

        question = "How are query embeddings used to search the FAISS vector index in RAG?"
        results = retriever.retrieve(question, top_k=3)

        assert len(results) == 3

        top_hit = results[0]
        # Rank 1 must be the RAG chunk
        assert top_hit.chunk_id == "architecture_p3_c1"
        assert top_hit.source_document == "rag_architecture.pdf"
        assert top_hit.page_number == 3
        assert "dense query embeddings" in top_hit.text

        # Scores must be ordered descending
        assert results[0].score > results[1].score
        assert results[1].score >= results[2].score

        # Relevant chunk must have strong semantic score (> 0.5 for all-MiniLM-L6-v2)
        assert top_hit.score > 0.5

        # Unrelated topics (biology, cooking) should have noticeably lower scores
        assert results[1].score < 0.35
        assert results[2].score < 0.35

    def test_real_top_k_override(self, indexed_corpus):
        """Verify top_k parameter overrides default_top_k in real search."""
        index, embedder = indexed_corpus
        retriever = Retriever(index=index, embedder=embedder, default_top_k=4)

        # Asking for top_k=1 should return only the single best match
        results = retriever.retrieve("Where is the Great Barrier Reef located?", top_k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "nature_p1_c0"
        assert results[0].source_document == "marine_biology.txt"
