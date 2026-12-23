"""
Run Evaluation — ContextIQ (Milestone 7)

Evaluates retrieval (and optionally generation) over the gold JSONL dataset
using the saved FAISS index, then prints a summary table and writes JSON
results for the dashboard / GET /api/evaluation.

Usage (run from the backend directory):
    python run_evaluation.py
    python run_evaluation.py --top-k 7
    python run_evaluation.py --skip-generation          # retrieval only, offline
    python run_evaluation.py --no-judge                 # lexical metrics only
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict

from app.embeddings import EmbeddingGenerator, FAISSIndex
from app.evaluation import evaluate_dataset, load_dataset, save_results
from app.retrieval import DEFAULT_TOP_K, Retriever


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evaluation" / "test_dataset.jsonl"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "metrics.json"
DEFAULT_INDEX_DIR = BACKEND_DIR / "data" / "index"


def print_summary(results: Dict[str, Any], output_path: Path) -> None:
    """Print a readable summary table of the evaluation results."""
    config = results["config"]
    retrieval = results["retrieval"]
    generation = results["generation"]
    top_k = config["top_k"]

    print("=" * 60)
    print("ContextIQ Evaluation Summary")
    print("=" * 60)
    print(
        f"Examples: {config['num_examples']} "
        f"({config['num_answerable']} answerable, "
        f"{config['num_unanswerable']} unanswerable) | top_k={top_k}"
    )
    print()
    print("Retrieval (averaged over answerable examples):")
    print(f"  Hit@{top_k}          : {retrieval['hit_at_k']:.4f}")
    print(f"  Recall@{top_k}       : {retrieval['recall_at_k']:.4f}")
    print(f"  MRR              : {retrieval['mrr']:.4f}")

    if generation is None:
        print()
        print("Generation: skipped (--skip-generation)")
    else:
        print()
        print(f"Generation (judge mode: {generation['judge_mode']}):")
        print(f"  Faithfulness     : {generation['faithfulness']:.4f}")
        print(f"  Answer correctness: {generation['answer_correctness']:.4f}")
        print(
            "  Negative refusal accuracy: "
            f"{generation['negative_refusal_accuracy']:.4f}"
        )

    print()
    print(f"Results saved to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate ContextIQ retrieval and generation quality."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the gold JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing the saved FAISS index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of passages to retrieve per query (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Where to write the metrics JSON file.",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Run retrieval metrics only (no LLM generation or judging).",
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
        help="Optional model override for generation/LLM judge.",
    )
    args = parser.parse_args()

    index_file = args.index_dir / "index.faiss"
    if not index_file.exists():
        print(
            f"No saved FAISS index found at {index_file}.\n"
            "Build one first from the backend directory: python build_index.py",
            file=sys.stderr,
        )
        return 1

    examples = load_dataset(args.dataset)

    index = FAISSIndex()
    index.load(args.index_dir)
    embedder = EmbeddingGenerator()
    retriever = Retriever(index=index, embedder=embedder, default_top_k=args.top_k)

    if not args.skip_generation and args.model:
        # Optional generation model override is passed to generate_answer; judge
        # model is picked up separately via GROQ_JUDGE_MODEL.
        import app.generation.service as generation_service

        generation_fn = (
            lambda question, chunks: generation_service.generate_answer(
                question, chunks, model=args.model
            )
        )
    else:
        generation_fn = None

    try:
        results = evaluate_dataset(
            examples=examples,
            retriever=retriever,
            top_k=args.top_k,
            generate_fn=generation_fn,
            skip_generation=args.skip_generation,
            use_llm_judge=not args.no_judge,
            judge_model=args.model,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    output_path = save_results(results, args.output)
    print_summary(results, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
