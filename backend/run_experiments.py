"""
Parameter Experiments — ContextIQ (Milestone 8)

Runs the existing evaluation for every combination of:
    chunk_size in [300, 500, 800]
    top_k      in [3, 5]

For each combination:
  1. Rebuilds a fresh FAISS index in a temporary directory (main index untouched).
  2. Remaps the gold relevant_chunk_ids from the baseline 500/50 chunking to the
     experiment chunking by matching overlapping character spans on the same
     page. Gold chunk IDs depend on chunk size, so this keeps retrieval metrics
     meaningful across chunk-size settings.
  3. Runs the existing evaluation (retrieval + generation + LLM judge/fallback).

Saves complete results to evaluation/experiments.json and prints one summary
table plus the best setting and why it was chosen.

Reranking is compared separately by run_reranking_experiment.py. No new dependencies are used.

Usage (run from the backend directory):
    python run_experiments.py
    python run_experiments.py --no-judge       # lexical generation metrics only
"""

import argparse
from collections import defaultdict
import tempfile
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
)
from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.evaluation import (
    EvaluationExample,
    evaluate_dataset,
    load_dataset,
    save_results,
)
from app.retrieval import Retriever
from build_index import build_index, collect_chunks


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

CHUNK_SIZES = [300, 500, 800]
TOP_K_VALUES = [3, 5]

DEFAULT_DOCUMENTS_DIR = BACKEND_DIR / "data" / "documents"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evaluation" / "test_dataset.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "experiments.json"

# Gold dataset chunk IDs were authored using these chunking settings.
BASELINE_CHUNK_SIZE = DEFAULT_CHUNK_SIZE
BASELINE_OVERLAP = DEFAULT_CHUNK_OVERLAP

# Metrics included in the equal-weight composite used to pick the best setting.
COMPOSITE_METRICS = (
    "hit_at_k",
    "recall_at_k",
    "mrr",
    "faithfulness",
    "answer_correctness",
    "negative_refusal_accuracy",
)


def _spans_overlap(base: TextChunk, target: TextChunk) -> bool:
    """True when two chunks on the same page share any source characters."""
    return max(base.start_char, target.start_char) < min(base.end_char, target.end_char)


def remap_examples_to_chunking(
    examples: Sequence[EvaluationExample],
    baseline_chunks: Sequence[TextChunk],
    target_chunks: Sequence[TextChunk],
) -> List[EvaluationExample]:
    """
    Remap gold relevant_chunk_ids from baseline chunking to target chunking.

    Each gold chunk ID is looked up in the baseline chunks, then replaced by
    every target chunk on the same page that overlaps its character span.
    Unanswerable examples (empty relevant list) stay empty.
    """
    baseline_by_id = {chunk.chunk_id: chunk for chunk in baseline_chunks}
    target_by_page: Dict[tuple, List[TextChunk]] = defaultdict(list)
    for chunk in target_chunks:
        target_by_page[(chunk.source_document, chunk.page_number)].append(chunk)

    remapped: List[EvaluationExample] = []
    for example in examples:
        new_ids: List[str] = []
        for gold_id in example.relevant_chunk_ids:
            base_chunk = baseline_by_id.get(gold_id)
            if base_chunk is None:
                raise ValueError(
                    f"Gold chunk ID '{gold_id}' not found in baseline "
                    f"({BASELINE_CHUNK_SIZE}/{BASELINE_OVERLAP}) chunking."
                )
            for target in target_by_page[
                (base_chunk.source_document, base_chunk.page_number)
            ]:
                if _spans_overlap(base_chunk, target) and target.chunk_id not in new_ids:
                    new_ids.append(target.chunk_id)
        remapped.append(
            EvaluationExample(
                query=example.query,
                relevant_chunk_ids=new_ids,
                reference_answer=example.reference_answer,
            )
        )
    return remapped


def summarize_setting(
    chunk_size: int,
    top_k: int,
    num_chunks: int,
    results: Dict[str, Any],
) -> Dict[str, Any]:
    """Flatten one evaluation result into a single table row."""
    retrieval = results["retrieval"]
    generation = results.get("generation") or {}
    return {
        "chunk_size": chunk_size,
        "top_k": top_k,
        "num_chunks": num_chunks,
        "hit_at_k": retrieval["hit_at_k"],
        "recall_at_k": retrieval["recall_at_k"],
        "mrr": retrieval["mrr"],
        "faithfulness": generation.get("faithfulness"),
        "answer_correctness": generation.get("answer_correctness"),
        "negative_refusal_accuracy": generation.get("negative_refusal_accuracy"),
        "judge_mode": generation.get("judge_mode"),
    }


def composite_score(row: Dict[str, Any]) -> float:
    """Equal-weight mean of all available summary metrics."""
    values = [
        float(row[metric])
        for metric in COMPOSITE_METRICS
        if row.get(metric) is not None
    ]
    return sum(values) / len(values) if values else 0.0


def select_best_setting(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pick the best setting by equal-weight composite score.

    Ties are broken by lower top_k (fewer retrieved chunks -> lower latency)
    and then smaller chunk_size.
    """
    if not summaries:
        raise ValueError("No experiment summaries available")

    best = max(
        summaries,
        key=lambda row: (
            composite_score(row),
            float(row.get("negative_refusal_accuracy") or 0.0),
            -int(row["top_k"]),
            -int(row["chunk_size"]),
        ),
    )
    score = composite_score(best)
    return {
        "chunk_size": best["chunk_size"],
        "top_k": best["top_k"],
        "composite_score": score,
        "metrics": {metric: best.get(metric) for metric in COMPOSITE_METRICS},
        "reason": (
            "Highest equal-weight mean of Hit@k, Recall@k, MRR, faithfulness, "
            "answer correctness, and negative refusal accuracy "
            f"({score:.4f}). Ties are broken by lower top_k, then smaller "
            "chunk size."
        ),
    }


def _format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_table(summaries: Sequence[Dict[str, Any]]) -> str:
    """Format experiment rows as one aligned plain-text table."""
    headers = [
        "chunk_size",
        "top_k",
        "Hit@k",
        "Recall@k",
        "MRR",
        "Faithfulness",
        "Answer correctness",
        "Negative refusal accuracy",
    ]
    widths = [10, 5, 7, 8, 7, 12, 18, 24]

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
                _format_metric(row["hit_at_k"]),
                _format_metric(row["recall_at_k"]),
                _format_metric(row["mrr"]),
                _format_metric(row["faithfulness"]),
                _format_metric(row["answer_correctness"]),
                _format_metric(row["negative_refusal_accuracy"]),
            ])
        )
    return "\n".join(lines)


def print_experiments_summary(payload: Dict[str, Any], output_path: Path) -> None:
    """Print the single results table, best setting, and output path."""
    summaries = [entry["summary"] for entry in payload["experiments"]]
    best = payload["best"]

    print("=" * 132)
    print("ContextIQ Milestone 8 Experiments: chunk_size x top_k")
    print("=" * 132)
    print(format_table(summaries))
    print()
    print(
        f"Best setting: chunk_size={best['chunk_size']}, "
        f"top_k={best['top_k']} (composite={best['composite_score']:.4f})"
    )
    print(f"Why: {best['reason']}")
    print(f"Full results saved to: {output_path}")


def run_experiments(
    chunk_sizes: Sequence[int] = CHUNK_SIZES,
    top_k_values: Sequence[int] = TOP_K_VALUES,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    use_llm_judge: bool = True,
    generate_fn: Optional[Callable[[str, Sequence[Any]], Dict[str, Any]]] = None,
    judge_client: Optional[Any] = None,
    judge_model: Optional[str] = None,
    embedder: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run the full chunk_size x top_k experiment grid and save results.

    ``generate_fn``, ``judge_client``, and ``embedder`` are injectable so tests
    can run fully offline with mocks and without loading the real model.
    """
    documents_dir = Path(documents_dir)
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)

    examples = load_dataset(dataset_path)

    # Baseline chunk spans are used to remap the gold chunk IDs for every
    # experiment chunk size. This does not write any index.
    baseline_chunks, _ = collect_chunks(
        documents_dir=documents_dir,
        chunk_size=BASELINE_CHUNK_SIZE,
        overlap=BASELINE_OVERLAP,
    )

    embedder = embedder or EmbeddingGenerator()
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

        for top_k in top_k_values:
            # Fresh temporary folder per combination; the main index is never touched.
            with tempfile.TemporaryDirectory(
                prefix=f"contextiq_exp_cs{chunk_size}_k{top_k}_"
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
                retriever = Retriever(
                    index=index,
                    embedder=embedder,
                    default_top_k=top_k,
                )

                results = evaluate_dataset(
                    examples=remapped_examples,
                    retriever=retriever,
                    top_k=top_k,
                    generate_fn=generate_fn,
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
            summaries.append(summary)
            experiment_entries.append({
                "chunk_size": chunk_size,
                "top_k": top_k,
                "num_chunks": build_summary["total_chunks"],
                "summary": summary,
                "results": results,
            })

    best = select_best_setting(summaries)
    payload: Dict[str, Any] = {
        "config": {
            "chunk_sizes": list(chunk_sizes),
            "top_k_values": list(top_k_values),
            "overlap": overlap,
            "baseline_chunk_size": BASELINE_CHUNK_SIZE,
            "baseline_overlap": BASELINE_OVERLAP,
            "num_examples": len(examples),
            "llm_judge_requested": bool(use_llm_judge),
            "selection_rule": (
                "Highest equal-weight mean of Hit@k, Recall@k, MRR, "
                "faithfulness, answer correctness, and negative refusal "
                "accuracy; ties broken by lower top_k then smaller chunk_size."
            ),
        },
        "experiments": experiment_entries,
        "best": best,
    }

    save_results(payload, output_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ContextIQ chunk_size x top_k parameter experiments."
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
        help="Where to write experiments.json.",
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
    if args.model:
        import app.generation.service as generation_service

        generate_fn = lambda question, chunks: generation_service.generate_answer(
            question, chunks, model=args.model
        )

    try:
        payload = run_experiments(
            documents_dir=args.documents_dir,
            dataset_path=args.dataset,
            output_path=args.output,
            use_llm_judge=not args.no_judge,
            generate_fn=generate_fn,
            judge_model=args.model,
        )
    except Exception as exc:
        print(f"Experiments failed: {exc}", file=sys.stderr)
        return 1

    print_experiments_summary(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
