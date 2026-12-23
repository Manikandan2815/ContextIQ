"""
Cross-Encoder Reranking Module — ContextIQ

Optional second-stage relevance scorer that runs after FAISS vector retrieval:

    query + candidate passages (from FAISS top-candidates)
        -> CrossEncoder predicts query-passage relevance scores
        -> passages sorted by rerank score, top_k returned

Why reranking:
    Bi-encoder embeddings (FAISS) are fast but score the query and document
    independently. A cross-encoder reads the query and passage together and can
    reorder the candidate pool more accurately. It is slower per pair, so it is
    only applied to a small candidate set retrieved by FAISS.

Notes:
    - Uses sentence-transformers CrossEncoder (already a project dependency).
    - Model is lazy-loaded on first use to keep imports lightweight.
    - Returned SearchResult.score is the rerank score; the original FAISS score
      is preserved in metadata["retrieval_score"].
"""

from typing import Any, List, Optional, Sequence

from sentence_transformers import CrossEncoder

from app.embeddings import SearchResult


DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")
    return query.strip()


def _validate_top_k(top_k: Optional[int]) -> Optional[int]:
    if top_k is None:
        return None
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got: {top_k}")
    return top_k


class CrossEncoderReranker:
    """Lazy-loading wrapper around a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, model: Any = None):
        self.model_name = model_name
        self._model = model

    @property
    def model(self) -> Any:
        """Load the CrossEncoder model on first access."""
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        """Return one relevance score per passage for the given query."""
        cleaned_query = _validate_query(query)
        passage_list = list(passages)
        if not passage_list:
            return []

        pairs = [(cleaned_query, str(passage)) for passage in passage_list]
        raw_scores = self.model.predict(pairs)
        return [float(score) for score in raw_scores]

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Reorder SearchResult items by cross-encoder score and return top_k.

        Original FAISS similarity scores are kept in metadata["retrieval_score"]
        so the two ranking stages remain inspectable.
        """
        cleaned_query = _validate_query(query)
        limit = _validate_top_k(top_k)

        result_list = list(results)
        if not result_list:
            return []

        for result in result_list:
            if not isinstance(result, SearchResult):
                raise ValueError(
                    f"Expected SearchResult items, got {type(result).__name__}"
                )

        scores = self.score(cleaned_query, [result.text for result in result_list])
        ranked = sorted(
            zip(result_list, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        if limit is not None:
            ranked = ranked[:limit]

        reranked: List[SearchResult] = []
        for result, rerank_score in ranked:
            metadata = dict(result.metadata) if isinstance(result.metadata, dict) else {}
            metadata["retrieval_score"] = result.score
            reranked.append(
                SearchResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    source_document=result.source_document,
                    page_number=result.page_number,
                    score=float(rerank_score),
                    metadata=metadata,
                )
            )
        return reranked


def rerank_results(
    query: str,
    results: Sequence[SearchResult],
    top_k: Optional[int] = None,
    reranker: Optional[CrossEncoderReranker] = None,
) -> List[SearchResult]:
    """Convenience helper to rerank results with an optional shared reranker."""
    active_reranker = reranker or CrossEncoderReranker()
    return active_reranker.rerank(query=query, results=results, top_k=top_k)
