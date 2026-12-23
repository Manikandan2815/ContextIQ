"""
Evaluation Runner — ContextIQ (Milestone 7)

Runs the gold dataset through retrieval (and optionally generation), computes
per-query and averaged retrieval/generation metrics, and produces a
JSON-serializable results dictionary.

Design notes:
  - Retrieval metrics are averaged over answerable examples only (those with a
    non-empty relevant_chunk_ids list), per the evaluation guide.
  - Unanswerable examples are tracked separately with a refusal accuracy score.
  - Generation evaluation is optional so retrieval-only runs work offline.
  - All dependencies (retriever, generator, judge client) are injectable so the
    runner is fully testable without loading models or calling Groq.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from app.evaluation.dataset import EvaluationExample
from app.evaluation.metrics import (
    hit_at_k,
    is_refusal_answer,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    score_generation,
)
from app.generation import generate_answer as default_generate_answer


def _chunk_value(chunk: Any, name: str) -> Any:
    """Read an attribute from a SearchResult-like object or a dict."""
    if isinstance(chunk, dict):
        return chunk.get(name)
    return getattr(chunk, name, None)


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _serialize_retrieved(chunks: Sequence[Any]) -> List[Dict[str, Any]]:
    serialized: List[Dict[str, Any]] = []
    for rank, chunk in enumerate(chunks, start=1):
        raw_score = _chunk_value(chunk, "score")
        serialized.append({
            "rank": rank,
            "chunk_id": _chunk_value(chunk, "chunk_id"),
            "score": float(raw_score) if raw_score is not None else None,
            "source_document": _chunk_value(chunk, "source_document"),
            "page_number": _chunk_value(chunk, "page_number"),
        })
    return serialized


def evaluate_dataset(
    examples: Sequence[EvaluationExample],
    retriever: Any,
    top_k: int = 4,
    generate_fn: Optional[Callable[[str, Sequence[Any]], Dict[str, Any]]] = None,
    skip_generation: bool = False,
    use_llm_judge: bool = True,
    judge_client: Optional[Any] = None,
    judge_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate retrieval (and optionally generation) over a list of examples.

    Args:
        examples: Gold EvaluationExample instances.
        retriever: Object with ``retrieve(query, top_k=k)`` returning ranked
            SearchResult-like items (with chunk_id, text, score, source_document,
            page_number).
        top_k: Number of passages to retrieve per query.
        generate_fn: Callable ``(question, chunks) -> dict`` returning at least
            ``answer`` and optionally ``grounded`` / ``citations``. Defaults to
            app.generation.generate_answer.
        skip_generation: If True, skip answer generation and generation metrics.
        use_llm_judge: If True, attempt Groq LLM judging with lexical fallback.
        judge_client: Optional injected Groq-compatible client for the judge.
        judge_model: Optional judge model override.

    Returns:
        Results dictionary with "config", "retrieval", "generation", and
        "per_query" sections.
    """
    if not examples:
        raise ValueError("No evaluation examples provided")

    generate_fn = generate_fn or default_generate_answer
    per_query: List[Dict[str, Any]] = []

    retrieval_hits: List[float] = []
    retrieval_recalls: List[float] = []
    retrieval_reciprocal_ranks: List[float] = []
    faithfulness_scores: List[float] = []
    correctness_scores: List[float] = []
    refusal_results: List[float] = []
    judge_modes: List[str] = []

    for example in examples:
        retrieved = list(retriever.retrieve(example.query, top_k=top_k))
        retrieved_ids = [_chunk_value(chunk, "chunk_id") for chunk in retrieved]

        row: Dict[str, Any] = {
            "query": example.query,
            "answerable": example.answerable,
            "relevant_chunk_ids": list(example.relevant_chunk_ids),
            "reference_answer": example.reference_answer,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved": _serialize_retrieved(retrieved),
            "retrieval": None,
            "generation": None,
        }

        if example.answerable:
            hit = hit_at_k(example.relevant_chunk_ids, retrieved_ids, top_k)
            recall = recall_at_k(example.relevant_chunk_ids, retrieved_ids, top_k)
            rank_score = reciprocal_rank(example.relevant_chunk_ids, retrieved_ids)
            row["retrieval"] = {
                "hit_at_k": hit,
                "recall_at_k": recall,
                "reciprocal_rank": rank_score,
            }
            retrieval_hits.append(hit)
            retrieval_recalls.append(recall)
            retrieval_reciprocal_ranks.append(rank_score)
        else:
            row["retrieval"] = {
                "hit_at_k": None,
                "recall_at_k": None,
                "reciprocal_rank": None,
            }

        if not skip_generation:
            gen_result = generate_fn(example.query, retrieved)
            answer = str(gen_result.get("answer", ""))
            grounded = gen_result.get("grounded")
            if grounded is None:
                grounded = not is_refusal_answer(answer)
            grounded = bool(grounded)

            context_texts = [
                str(_chunk_value(chunk, "text") or "") for chunk in retrieved
            ]
            scores = score_generation(
                question=example.query,
                answer=answer,
                reference_answer=example.reference_answer,
                context_texts=context_texts,
                client=judge_client,
                model=judge_model,
                use_llm_judge=use_llm_judge,
            )

            generation_row: Dict[str, Any] = {
                "answer": answer,
                "grounded": grounded,
                "citations": gen_result.get("citations", []),
                "faithfulness": scores["faithfulness"],
                "answer_correctness": scores["answer_correctness"],
                "judge": scores.get("judge", "unknown"),
                "rationale": scores.get("rationale", ""),
            }
            if "judge_error" in scores:
                generation_row["judge_error"] = scores["judge_error"]
            if "judge_model" in scores:
                generation_row["judge_model"] = scores["judge_model"]

            if not example.answerable:
                correct_refusal = bool(
                    (not grounded) or is_refusal_answer(answer)
                )
                generation_row["correct_refusal"] = correct_refusal
                refusal_results.append(1.0 if correct_refusal else 0.0)

            row["generation"] = generation_row

            faithfulness_scores.append(float(scores["faithfulness"]))
            correctness_scores.append(float(scores["answer_correctness"]))
            judge_modes.append(str(scores.get("judge", "unknown")))

        per_query.append(row)

    answerable_count = sum(1 for ex in examples if ex.answerable)
    unanswerable_count = len(examples) - answerable_count

    results: Dict[str, Any] = {
        "config": {
            "top_k": top_k,
            "num_examples": len(examples),
            "num_answerable": answerable_count,
            "num_unanswerable": unanswerable_count,
            "generation_evaluated": not skip_generation,
            "llm_judge_requested": bool(use_llm_judge and not skip_generation),
        },
        "retrieval": {
            "hit_at_k": _mean(retrieval_hits),
            "recall_at_k": _mean(retrieval_recalls),
            "mrr": _mean(retrieval_reciprocal_ranks),
        },
        "generation": None,
        "per_query": per_query,
    }

    if not skip_generation:
        unique_modes = sorted(set(judge_modes))
        results["generation"] = {
            "faithfulness": _mean(faithfulness_scores),
            "answer_correctness": _mean(correctness_scores),
            "negative_refusal_accuracy": _mean(refusal_results),
            "judge_mode": unique_modes[0] if len(unique_modes) == 1 else "mixed",
        }

    return results


def save_results(results: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Write evaluation results as indented JSON, creating parent directories."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    return output_path
