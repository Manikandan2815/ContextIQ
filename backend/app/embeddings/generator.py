"""
Embedding Generation Module — ContextIQ

This module handles converting text passages and user queries into dense numerical
vectors (embeddings) using the sentence-transformers library.

Key design principles:
  1. Default model: 'sentence-transformers/all-MiniLM-L6-v2' (384 dimensions).
  2. L2 Normalization: All vectors are normalized to unit length so that inner product
     dot products in FAISS directly compute exact Cosine Similarity.
  3. Modularity: Decoupled from vector indexing and storage.
  4. Input Validation: Strictly checks input types, dimension match, and empty strings.
"""

from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

from app.chunking import TextChunk


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


class EmbeddingGenerator:
    """
    Generates dense vector embeddings using a local SentenceTransformer model.

    Attributes:
        model_name: HuggingFace model repository ID or local path.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._dimension = DEFAULT_EMBEDDING_DIM

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first access to keep imports lightweight."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
            if hasattr(self._model, "get_embedding_dimension"):
                self._dimension = self._model.get_embedding_dimension()
            else:
                self._dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def dimension(self) -> int:
        """The dimensionality of vectors produced by this model (e.g. 384)."""
        _ = self.model  # Ensure model is initialized
        return self._dimension

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode a list of text strings into L2-normalized float32 vectors.

        Args:
            texts: List of strings to encode.

        Returns:
            np.ndarray: 2D array of shape (len(texts), dimension), dtype float32.

        Raises:
            ValueError: If texts is not a list, or contains empty/invalid strings.
        """
        if not isinstance(texts, list):
            raise ValueError(f"Expected a list of strings, got {type(texts).__name__}")

        if len(texts) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)

        for idx, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(f"Item at index {idx} is not a string: {type(text).__name__}")
            if not text.strip():
                raise ValueError(f"Item at index {idx} is empty or whitespace-only")

        # normalize_embeddings=True ensures ||v||_2 = 1.0 (unit norm)
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.astype(np.float32)

    def embed_chunks(self, chunks: List[TextChunk]) -> np.ndarray:
        """
        Extract text from a list of TextChunk objects and return their normalized embeddings.

        Args:
            chunks: List of TextChunk instances from app.chunking.

        Returns:
            np.ndarray: 2D array of shape (len(chunks), dimension).

        Raises:
            ValueError: If chunks list is invalid or contains non-TextChunk objects.
        """
        if not isinstance(chunks, list):
            raise ValueError(f"Expected a list of TextChunk objects, got {type(chunks).__name__}")

        if len(chunks) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)

        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, TextChunk):
                raise ValueError(
                    f"Item at index {idx} is not a TextChunk instance: {type(chunk).__name__}"
                )

        texts = [chunk.text for chunk in chunks]
        return self.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Encode a single search query string into a 2D normalized vector.

        Args:
            query: The user's search query string.

        Returns:
            np.ndarray: 2D array of shape (1, dimension), dtype float32.

        Raises:
            ValueError: If query is empty or not a string.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        embeddings = self.embed_texts([query])
        return embeddings
