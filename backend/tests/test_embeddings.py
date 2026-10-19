"""
Tests for Embeddings and FAISS Indexing Modules — ContextIQ

Test Coverage:
  1. Generating embeddings for multiple TextChunk objects.
  2. Verifying correct embedding dimensions (384 dimensions for all-MiniLM-L6-v2).
  3. Handling empty input (empty lists return empty arrays without crashing).
  4. End-to-end controlled similarity search: query retrieves the semantically relevant chunk.
  5. Preservation of source metadata, page numbers, and chunk IDs in search results.
  6. Rejection of invalid search queries (empty string, wrong vector shape, invalid top_k).
  7. Index persistence: saving and loading FAISS index and metadata to/from disk.
"""

from pathlib import Path
import numpy as np
import pytest

from app.chunking import TextChunk
from app.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingGenerator,
    FAISSIndex,
    SearchResult,
)


@pytest.fixture(scope="module")
def shared_embedder():
    """Module-scoped embedding generator to reuse cached model weights across tests."""
    return EmbeddingGenerator()


def make_chunk(chunk_id: str, text: str, page_number: int = 1, filename: str = "doc.txt") -> TextChunk:
    """Helper to construct a mock TextChunk."""
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        char_count=len(text),
        source_document=filename,
        page_number=page_number,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        metadata={"source": filename, "page": page_number, "sample": True},
    )


def test_embedding_dimension_and_shape(shared_embedder: EmbeddingGenerator):
    """Verify that generated embeddings match the expected 384-dimensional space."""
    assert shared_embedder.dimension == DEFAULT_EMBEDDING_DIM

    texts = [
        "Retrieval-Augmented Generation enhances LLM factual accuracy.",
        "FAISS provides high-performance vector similarity search.",
    ]
    embeddings = shared_embedder.embed_texts(texts)

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (2, DEFAULT_EMBEDDING_DIM)
    assert embeddings.dtype == np.float32


def test_embedding_normalization(shared_embedder: EmbeddingGenerator):
    """Verify that output vectors have unit L2 norm (||v||_2 == 1.0)."""
    texts = ["Cosine similarity requires normalized vectors."]
    embeddings = shared_embedder.embed_texts(texts)

    # Compute Euclidean (L2) norm of the vector
    norm = np.linalg.norm(embeddings[0])
    assert pytest.approx(norm, abs=1e-5) == 1.0


def test_embed_chunks(shared_embedder: EmbeddingGenerator):
    """Verify that TextChunk objects can be directly embedded."""
    chunks = [
        make_chunk("c1", "Sentence Transformers generate dense semantic vectors."),
        make_chunk("c2", "Vector databases store embeddings for nearest-neighbor lookups."),
    ]
    embeddings = shared_embedder.embed_chunks(chunks)

    assert embeddings.shape == (2, DEFAULT_EMBEDDING_DIM)


def test_empty_input_handling(shared_embedder: EmbeddingGenerator):
    """Verify that passing empty lists returns empty 2D arrays without crashing."""
    empty_text_emb = shared_embedder.embed_texts([])
    assert empty_text_emb.shape == (0, DEFAULT_EMBEDDING_DIM)

    empty_chunk_emb = shared_embedder.embed_chunks([])
    assert empty_chunk_emb.shape == (0, DEFAULT_EMBEDDING_DIM)

    index = FAISSIndex()
    assert index.total_vectors == 0
    # Search on empty index returns empty list
    query_vec = np.random.randn(1, DEFAULT_EMBEDDING_DIM).astype(np.float32)
    results = index.search(query_vec, top_k=3)
    assert results == []


def test_controlled_similarity_search(shared_embedder: EmbeddingGenerator):
    """
    Controlled semantic similarity test:
      We index three distinct topics:
        A. Astronomy (planets in the solar system)
        B. Programming (Python for artificial intelligence)
        C. Botany (Photosynthesis in green plants)
      Query: 'Which programming language is commonly used in artificial intelligence?'
      Expected: Chunk B must rank #1 with the highest cosine similarity.
    """
    chunk_a = make_chunk(
        "astronomy_p1_c0",
        "The solar system consists of eight planets orbiting the sun including Mars and Jupiter.",
        page_number=1,
        filename="space.txt",
    )
    chunk_b = make_chunk(
        "python_p2_c0",
        "Python is a versatile programming language widely adopted for artificial intelligence, machine learning, and data analysis.",
        page_number=2,
        filename="programming.pdf",
    )
    chunk_c = make_chunk(
        "biology_p1_c0",
        "Photosynthesis is the chemical process through which plants use sunlight to synthesize nutrients.",
        page_number=1,
        filename="biology.txt",
    )

    chunks = [chunk_a, chunk_b, chunk_c]
    embeddings = shared_embedder.embed_chunks(chunks)

    index = FAISSIndex(dimension=shared_embedder.dimension)
    index.add_chunks(chunks, embeddings)
    assert index.total_vectors == 3

    # Query for programming language in AI
    query = "Which programming language is commonly used in artificial intelligence?"
    query_vec = shared_embedder.embed_query(query)

    results = index.search(query_vec, top_k=3)

    assert len(results) == 3
    top_hit = results[0]

    # Chunk B must be the top hit
    assert top_hit.chunk_id == "python_p2_c0"
    assert top_hit.source_document == "programming.pdf"
    assert top_hit.page_number == 2
    assert "Python" in top_hit.text

    # Semantic similarity score of top hit should be significantly higher than unrelated topics
    assert top_hit.score > results[1].score
    assert top_hit.score > 0.5  # Strong semantic alignment


def test_invalid_query_inputs(shared_embedder: EmbeddingGenerator):
    """Verify that invalid queries are caught and descriptive ValueErrors are raised."""
    # Empty query string
    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        shared_embedder.embed_query("")

    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        shared_embedder.embed_query("    \t\n  ")

    index = FAISSIndex()
    # Invalid top_k
    dummy_vec = np.zeros((1, DEFAULT_EMBEDDING_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        index.search(dummy_vec, top_k=0)

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        index.search(dummy_vec, top_k=-5)

    # Wrong vector shape
    wrong_dim_vec = np.zeros((1, 128), dtype=np.float32)
    with pytest.raises(ValueError, match="Query vector shape must be"):
        index.search(wrong_dim_vec, top_k=2)


def test_faiss_index_persistence(shared_embedder: EmbeddingGenerator, tmp_path: Path):
    """Verify that a FAISS index and metadata store can be saved to disk and reloaded identically."""
    chunk = make_chunk("persist_p1_c0", "Persistent vector indexing is vital for RAG apps.")
    embeddings = shared_embedder.embed_chunks([chunk])

    index = FAISSIndex()
    index.add_chunks([chunk], embeddings)

    save_dir = tmp_path / "saved_index"
    index.save(save_dir)

    assert (save_dir / "index.faiss").exists()
    assert (save_dir / "metadata.json").exists()

    # Load into fresh index
    loaded_index = FAISSIndex()
    loaded_index.load(save_dir)

    assert loaded_index.total_vectors == 1
    assert loaded_index.dimension == DEFAULT_EMBEDDING_DIM
    assert loaded_index.metadata_store[0]["chunk_id"] == "persist_p1_c0"

    # Search on loaded index
    query_vec = shared_embedder.embed_query("Tell me about persistent vector indexing")
    results = loaded_index.search(query_vec, top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "persist_p1_c0"
