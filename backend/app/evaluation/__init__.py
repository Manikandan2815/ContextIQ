"""
Evaluation Package — ContextIQ (Milestone 7)

Exports:
    - EvaluationExample: Gold Q&A example dataclass.
    - load_dataset: Load and validate the JSONL evaluation dataset.
    - validate_example: Validate a single parsed example dictionary.
    - Retrieval metrics: hit_at_k, recall_at_k, reciprocal_rank,
      mean_reciprocal_rank.
    - Lexical generation metrics: tokenize, token_f1, lexical_faithfulness,
      is_refusal_answer, normalize_answer.
    - LLM judge helpers: build_judge_prompt, parse_judge_response,
      judge_with_groq, lexical_generation_scores, score_generation.
    - Runner: evaluate_dataset, save_results.
"""

from app.evaluation.dataset import (
    EvaluationExample,
    load_dataset,
    validate_example,
)
from app.evaluation.metrics import (
    build_judge_prompt,
    hit_at_k,
    is_refusal_answer,
    judge_with_groq,
    lexical_faithfulness,
    lexical_generation_scores,
    mean_reciprocal_rank,
    normalize_answer,
    parse_judge_response,
    recall_at_k,
    reciprocal_rank,
    score_generation,
    token_f1,
    tokenize,
)
from app.evaluation.runner import evaluate_dataset, save_results

__all__ = [
    "EvaluationExample",
    "build_judge_prompt",
    "evaluate_dataset",
    "hit_at_k",
    "is_refusal_answer",
    "judge_with_groq",
    "lexical_faithfulness",
    "lexical_generation_scores",
    "load_dataset",
    "mean_reciprocal_rank",
    "normalize_answer",
    "parse_judge_response",
    "recall_at_k",
    "reciprocal_rank",
    "save_results",
    "score_generation",
    "token_f1",
    "tokenize",
    "validate_example",
]
