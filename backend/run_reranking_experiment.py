"""
Reranking Experiment — ContextIQ (Milestone 8 follow-up)

Compares plain FAISS retrieval against FAISS retrieval followed by a local
cross-encoder reranker (sentence-transformers CrossEncoder). For every
combination of:

    chunk_size in [300, 500, 800]
    top_k      in [3, 5]
    rerank     in [False, True]

it rebuilds a fresh FAISS index in a temporary directory (the main index is
never touched), remaps the gold chunk IDs to the experiment chunking, and runs
the existing evaluation. When reranking is enabled, FAISS fetches a wider
candidate pool (default 10) and the cross-encoder reorders it down to top_k.

Saves full results to evaluation/reranking.json and prints one comparison
table plus the best setting and the reranking deltas.

Usage (run from the backend directory):
    python run_reranking_experiment.py                 # full evaluation
    python run_reranking_experiment.py --skip-generation  # retrieval metrics only
    python run_reranking_experiment.py --no-judge      # lexical generation metrics
"""

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.chunking import DEFAULT_CHUNK_OVERLAP
from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.evaluation import evaluate_dataset, load_dataset, save_results
from app.reranking import (
    DEFAULT_RERANK_MODEL,
    CrossEncoderReranker,
)
from app.retrieval import DEFAULT_RERANK_CANDIDATE_K, Retriever
from build_index import build_index, collect_chunks
from run_experiments import (
    BASELINE_CHUNK_SIZE,
    BASELINE_OVERLAP,
    CHUNK_SIZES,
    COMPOSITE_METRICS,
    DEFAULT_DATASET_PATH,
    DEFAULT_DOCUMENTS_DIR,
    PROJECT_ROOT,
    TOP_K_VALUES,
    composite_score,
    remap_examples_to_chunking,
    summarize_setting,
)


DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "reranking.json"
RERANK_OPTIONS = (False, True)


def _format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def select_best_setting(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pick the best row by equal-weight composite of available summary metrics.

    Ties prefer no reranking (lower latency), then lower top_k, then smaller
    chunk_size.
    """
    if not summaries:
        raise ValueError("No experiment summaries available")

    best = max(
        summaries,
        key=lambda row: (
            composite_score(row),
            -int(bool(row.get("rerank"))),
            -int(row["top_k"]),
            -int(row["chunk_size"]),
        ),
    )
    score = composite_score(best)
    return {
        "chunk_size": best["chunk_size"],
        "top_k": best["top_k"],
        "rerank": bool(best["rerank"]),
        "composite_score": score,
        "metrics": {metric: best.get(metric) for metric in COMPOSITE_METRICS},
        "reason": (
            "Highest equal-weight mean of available summary metrics "
            f"({score:.4f}). Ties prefer no reranking, then lower top_k, "
            "then smaller chunk size."
        ),
    }


def build_comparison(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pair baseline and reranked rows and record metric deltas."""
    by_key = {
        (row["chunk_size"], row["top_k"], bool(row["rerank"])): row
        for row in summaries
    }
    pairs = sorted({
        (row["chunk_size"], row["top_k"]) for row in summaries
    })
    comparison: List[Dict[str, Any]] = []
    for chunk_size, top_k in pairs:
        baseline = by_key.get((chunk_size, top_k, False))
        reranked = by_key.get((chunk_size, top_k, True))
        if baseline is None or reranked is None:
            continue
        deltas: Dict[str, float] = {}
        for metric in COMPOSITE_METRICS:
            if baseline.get(metric) is not None and reranked.get(metric) is not None:
                deltas[metric] = float(reranked[metric]) - float(baseline[metric])
        comparison.append({
            "chunk_size": chunk_size,
            "top_k": top_k,
            "baseline_composite": composite_score(baseline),
            "reranked_composite": composite_score(reranked),
            "composite_delta": composite_score(reranked) - composite_score(baseline),
            "deltas": deltas,
        })
    return comparison


def format_table(summaries: Sequence[Dict[str, Any]]) -> str:
    """Format reranking results as one aligned plain-text table."""
    headers = [
        "chunk_size",
        "top_k",
        "rerank",
        "Hit@k",
        "Recall@k",
        "MRR",
        "Faithfulness",
        "Answer correctness",
        "Negative refusal accuracy",
    ]
    widths = [10, 5, 6, 7, 8, 7, 12, 18, 24]

    def format_row(cells: Sequence[str]) -> str:
        return " | ".join(str(cell).ljust(width) for cell, width in zip(cells, widths))

    lines = [
        format_row(headers),
        "-+-".join("-" * width for width in widths),
    ]
    for row in summaries:
        lines.append(
            format_row([
                str(row["chunk_size"]),
                str(row["top_k"]),
                "yes" if row["rerank"] else "no",
                _format_metric(row["hit_at_k"]),
                _format_metric(row["recall_at_k"]),
                _format_metric(row["mrr"]),
                _format_metric(row["faithfulness"]),
                _format_metric(row["answer_correctness"]),
                _format_metric(row["negative_refusal_accuracy"]),
            ])
        )
    return "\n".join(lines)


def print_summary(payload: Dict[str, Any], output_path: Path) -> None:
    """Print the comparison table, reranking deltas, best row, and output path."""
    summaries = [entry["summary"] for entry in payload["experiments"]]
    comparison = payload["comparison"]
    best = payload["best"]

    improved_mrr = sum(
        1 for row in comparison if row["deltas"].get("mrr", 0.0) > 0
    )
    improved_composite = sum(
        1 for row in comparison if row["composite_delta"] > 0
    )

    print("=" * 148)
    print("ContextIQ Reranking Experiment: FAISS only vs cross-encoder reranker")
    print(f"Rerank model: {payload['config']['rerank_model']} | "
          f"candidate pool: {payload['config']['rerank_candidate_k']}")
    print("=" * 148)
    print(format_table(summaries))
    print()
    print(
        f"Reranking improved MRR in {improved_mrr}/{len(comparison)} given "
        f"(chunk_size, top_k) settings and improved the composite in "
        f"{improved_composite}/{len(comparison)}."
    )
    for row in comparison:
        print(
            f"  chunk_size={row['chunk_size']}, top_k={row['top_k']}: "
            f"composite {row['baseline_composite']:.4f} -> "
            f"{row['reranked_composite']:.4f} "
            f"(delta {row['composite_delta']:+.4f})"
        )
    print()
    print(
        f"Best setting: chunk_size={best['chunk_size']}, "
        f"top_k={best['top_k']}, rerank={best['rerank']} "
        f"(composite={best['composite_score']:.4f})"
    )
    print(f"Why: {best['reason']}")
    print(f"Full results saved to: {output_path}")


def run_reranking_experiment(
    chunk_sizes: Sequence[int] = CHUNK_SIZES,
    top_k_values: Sequence[int] = TOP_K_VALUES,
    rerank_options: Sequence[bool] = RERANK_OPTIONS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    rerank_candidate_k: int = DEFAULT_RERANK_CANDIDATE_K,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    skip_generation: bool = False,
    use_llm_judge: bool = True,
    generate_fn: Optional[Callable[[str, Sequence[Any]], Dict[str, Any]]] = None,
    judge_client: Optional[Any] = None,
    judge_model: Optional[str] = None,
    embedder: Optional[Any] = None,
    reranker: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run the chunk_size x top_k x rerank experiment grid and save results.

    ``generate_fn``, ``judge_client``, ``embedder``, and ``reranker`` are
    injectable so tests can run fully offline with mocks and without loading
    any real model.
    """
    documents_dir = Path(documents_dir)
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    rerank_flags = [bool(option) for option in rerank_options]
    if not rerank_flags:
        raise ValueError("rerank_options must contain at least one value")

    examples = load_dataset(dataset_path)
    baseline_chunks, _ = collect_chunks(
        documents_dir=documents_dir,
        chunk_size=BASELINE_CHUNK_SIZE,
        overlap=BASELINE_OVERLAP,
    )

    embedder = embedder or EmbeddingGenerator()
    if reranker is None and any(rerank_flags):
        reranker = CrossEncoderReranker()
    if reranker is not None and not hasattr(reranker, "rerank"):
        raise ValueError("reranker must provide a rerank(query, results, top_k) method")

    experiment_entries: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        target_chunks, _ = collect_chunks(
            documents_dir=documents_dir,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        remapped_examples = remap_examples_to_chunking(
            examples=examples,
            baseline_chunks=baseline_chunks,
            target_chunks=target_chunks,
        )

        # Build once per chunk size and reuse the loaded index for every
        # top_k and rerank option. The temporary folder is removed afterwards.
        with tempfile.TemporaryDirectory(
            prefix=f"contextiq_rerank_cs{chunk_size}_"
        ) as temp_dir:
            build_summary = build_index(
                documents_dir=documents_dir,
                index_dir=Path(temp_dir),
                chunk_size=chunk_size,
                overlap=overlap,
                embedder=embedder,
            )
            index = FAISSIndex()
            index.load(temp_dir)

            for top_k in top_k_values:
                for rerank in rerank_flags:
                    retriever = Retriever(
                        index=index,
                        embedder=embedder,
                        default_top_k=top_k,
                        reranker=reranker if rerank else None,
                        rerank_candidate_k=rerank_candidate_k,
                    )
                    results = evaluate_dataset(
                        examples=remapped_examples,
                        retriever=retriever,
                        top_k=top_k,
                        generate_fn=generate_fn,
                        skip_generation=skip_generation,
                        use_llm_judge=use_llm_judge,
                        judge_client=judge_client,
                        judge_model=judge_model,
                    )

                    summary = summarize_setting(
                        chunk_size=chunk_size,
                        top_k=top_k,
                        num_chunks=build_summary["total_chunks"],
                        results=results,
                    )
                    summary["rerank"] = rerank
                    summaries.append(summary)
                    experiment_entries.append({
                        "chunk_size": chunk_size,
                        "top_k": top_k,
                        "rerank": rerank,
                        "num_chunks": build_summary["total_chunks"],
                        "summary": summary,
                        "results": results,
                    })

    comparison = build_comparison(summaries)
    best = select_best_setting(summaries)
    payload: Dict[str, Any] = {
        "config": {
            "chunk_sizes": list(chunk_sizes),
            "top_k_values": list(top_k_values),
            "rerank_options": rerank_flags,
            "rerank_model": DEFAULT_RERANK_MODEL,
            "rerank_candidate_k": rerank_candidate_k,
            "overlap": overlap,
            "baseline_chunk_size": BASELINE_CHUNK_SIZE,
            "baseline_overlap": BASELINE_OVERLAP,
            "num_examples": len(examples),
            "skip_generation": bool(skip_generation),
            "llm_judge_requested": bool(
                use_llm_judge and not skip_generation
            ),
            "selection_rule": (
                "Highest equal-weight mean of available summary metrics; "
                "ties prefer no reranking, lower top_k, then smaller chunk_size."
            ),
        },
        "experiments": experiment_entries,
        "comparison": comparison,
        "best": best,
    }

    save_results(payload, output_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare FAISS-only retrieval against cross-encoder reranking."
    )
    parser.add_argument(
        "--documents-dir",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIR,
        help="Directory containing PDF/TXT source documents.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the gold JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Where to write reranking.json.",
    )
    parser.add_argument(
        "--rerank-candidate-k",
        type=int,
        default=DEFAULT_RERANK_CANDIDATE_K,
        help=f"FAISS candidate pool size when reranking (default: {DEFAULT_RERANK_CANDIDATE_K}).",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Compare retrieval metrics only (no answer generation).",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Use deterministic lexical generation metrics instead of Groq judge.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Groq model override for generation and judge.",
    )
    args = parser.parse_args()

    generate_fn = None
    if args.model and not args.skip_generation:
        import app.generation.service as generation_service

        generate_fn = lambda question, chunks: generation_service.generate_answer(
            question, chunks, model=args.model
        )

    try:
        payload = run_reranking_experiment(
            documents_dir=args.documents_dir,
            dataset_path=args.dataset,
            output_path=args.output,
            rerank_candidate_k=args.rerank_candidate_k,
            skip_generation=args.skip_generation,
            use_llm_judge=not args.no_judge,
            generate_fn=generate_fn,
            judge_model=args.model,
        )
    except Exception as exc:
        print(f"Reranking experiment failed: {exc}", file=sys.stderr)
        return 1

    print_summary(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
