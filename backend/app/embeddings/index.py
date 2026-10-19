"""
FAISS Vector Index Module — ContextIQ

This module manages vector indexing, similarity search, and document metadata mappings
using Facebook AI Similarity Search (FAISS).

Key design principles:
  1. Inner Product Index (IndexFlatIP): When embeddings are normalized, inner product
     is mathematically identical to Cosine Similarity.
  2. Parallel Metadata Store: FAISS only indexes numeric vectors by integer ID (0..N-1).
     We maintain an aligned Python metadata list so every search hit immediately maps
     back to its original chunk_id, source_document, page_number, and text.
  3. Score Transparency: Cosine similarity returns scores where 1.0 represents an
     exact match and lower scores reflect reduced semantic similarity.
  4. Persistence: Supports saving and loading both the FAISS binary index and metadata
     JSON file to/from disk.
"""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import faiss
import numpy as np

from app.chunking import TextChunk
from app.embeddings.generator import DEFAULT_EMBEDDING_DIM


@dataclass
class SearchResult:
    """
    Represents a single passage retrieved from the vector index.

    Attributes:
        chunk_id: Stable identifier of the chunk (e.g. "report.pdf_p1_c0").
        text: Original passage text content.
        source_document: Name of the originating document.
        page_number: 1-indexed page number where the chunk appeared.
        score: Cosine similarity score between the query and this passage.
        metadata: Full chunk metadata dictionary.
    """
    chunk_id: str
    text: str
    source_document: str
    page_number: int
    score: float
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert SearchResult to standard dictionary."""
        return asdict(self)


class FAISSIndex:
    """
    Wraps a FAISS IndexFlatIP index with aligned TextChunk metadata.

    Attributes:
        dimension: Dimensionality of vectors stored in this index (e.g. 384).
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIM):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata_store: List[Dict[str, Any]] = []

    @property
    def total_vectors(self) -> int:
        """Return the number of vectors currently stored in the index."""
        return self.index.ntotal

    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray) -> None:
        """
        Add chunk text vectors to the FAISS index and align their metadata.

        Args:
            chunks: List of TextChunk objects.
            embeddings: 2D numpy array of shape (len(chunks), dimension).

        Raises:
            ValueError: If lengths do not match or vector dimensions are incorrect.
        """
        if len(chunks) == 0:
            return

        if not isinstance(embeddings, np.ndarray):
            raise ValueError(f"Embeddings must be a numpy array, got {type(embeddings).__name__}")

        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2-dimensional (N, dim), got {embeddings.ndim}D")

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Mismatch: got {len(chunks)} chunks but {embeddings.shape[0]} embedding vectors"
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension mismatch: index expects {self.dimension}, got {embeddings.shape[1]}"
            )

        # Ensure embeddings are float32 and normalized for cosine similarity
        vectors = embeddings.astype(np.float32).copy()
        faiss.normalize_L2(vectors)

        # Add vectors into FAISS index
        self.index.add(vectors)

        # Append corresponding chunk metadata in exact identical order
        for chunk in chunks:
            self.metadata_store.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source_document": chunk.source_document,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "metadata": chunk.metadata,
            })

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """
        Query the FAISS index for the top-k most semantically similar chunks.

        Args:
            query_vector: 2D numpy array of shape (1, dimension).
            top_k: Number of nearest neighbors to retrieve.

        Returns:
            List of SearchResult objects sorted in descending order of similarity.

        Raises:
            ValueError: If query_vector or top_k is invalid.
        """
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if not isinstance(query_vector, np.ndarray):
            raise ValueError(f"query_vector must be a numpy array, got {type(query_vector).__name__}")

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        if query_vector.shape != (1, self.dimension):
            raise ValueError(
                f"Query vector shape must be (1, {self.dimension}), got {query_vector.shape}"
            )

        if self.total_vectors == 0:
            return []

        # Normalize query vector for cosine similarity
        q = query_vector.astype(np.float32).copy()
        faiss.normalize_L2(q)

        # Restrict k to available vectors
        effective_k = min(top_k, self.total_vectors)

        distances, indices = self.index.search(q, effective_k)

        results: List[SearchResult] = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:
                # FAISS returns -1 for unfilled slots
                continue

            meta = self.metadata_store[idx]
            result = SearchResult(
                chunk_id=meta["chunk_id"],
                text=meta["text"],
                source_document=meta["source_document"],
                page_number=meta["page_number"],
                score=float(score),
                metadata=meta["metadata"],
            )
            results.append(result)

        return results

    def save(self, directory: Union[str, Path]) -> None:
        """
        Save the FAISS index binary and metadata mapping JSON to a directory.

        Args:
            directory: Directory path where index.faiss and metadata.json will be saved.
        """
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        index_file = dir_path / "index.faiss"
        metadata_file = dir_path / "metadata.json"

        faiss.write_index(self.index, str(index_file))
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.metadata_store, f, indent=2)

    def load(self, directory: Union[str, Path]) -> None:
        """
        Load a saved FAISS index binary and metadata mapping JSON from a directory.

        Args:
            directory: Directory containing index.faiss and metadata.json.

        Raises:
            FileNotFoundError: If index.faiss or metadata.json does not exist.
        """
        dir_path = Path(directory)
        index_file = dir_path / "index.faiss"
        metadata_file = dir_path / "metadata.json"

        if not index_file.exists():
            raise FileNotFoundError(f"FAISS index file not found at: {index_file}")
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found at: {metadata_file}")

        self.index = faiss.read_index(str(index_file))
        self.dimension = self.index.d

        with open(metadata_file, "r", encoding="utf-8") as f:
            self.metadata_store = json.load(f)
