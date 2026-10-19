"""
Embeddings and Vector Index Package — ContextIQ

Exports:
    - EmbeddingGenerator: Generates dense vector embeddings using Sentence Transformers.
    - FAISSIndex: FAISS vector storage and similarity search index.
    - SearchResult: Dataclass representing a retrieved passage and similarity score.
    - DEFAULT_MODEL_NAME: Default Sentence Transformer model.
    - DEFAULT_EMBEDDING_DIM: Default vector dimension (384).
"""

from app.embeddings.generator import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingGenerator,
)
from app.embeddings.index import (
    FAISSIndex,
    SearchResult,
)

__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_MODEL_NAME",
    "EmbeddingGenerator",
    "FAISSIndex",
    "SearchResult",
]
