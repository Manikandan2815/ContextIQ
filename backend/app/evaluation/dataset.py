"""
Evaluation Dataset Loader — ContextIQ (Milestone 7)

Loads and validates the manually curated JSONL gold evaluation dataset.

Dataset format (one JSON object per line):
    {
        "query": "What is ...",
        "relevant_chunk_ids": ["doc.pdf_p1_c0", "doc.pdf_p1_c1"],
        "reference_answer": "The answer is ..."
    }

Blank lines and lines starting with '#' are ignored. Unanswerable questions
are represented by an empty ``relevant_chunk_ids`` list and a reference
answer equal to the standard "I don't know" fallback message.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Union


@dataclass(frozen=True)
class EvaluationExample:
    """A single gold-standard question/answer example."""

    query: str
    relevant_chunk_ids: List[str]
    reference_answer: str

    @property
    def answerable(self) -> bool:
        """True when the example has at least one gold relevant chunk."""
        return len(self.relevant_chunk_ids) > 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "query": self.query,
            "relevant_chunk_ids": list(self.relevant_chunk_ids),
            "reference_answer": self.reference_answer,
        }


def validate_example(data: Any, context: str = "example") -> EvaluationExample:
    """
    Validate raw parsed JSON data and return an EvaluationExample.

    Raises:
        ValueError: If any required field is missing or has an invalid type.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{context}: expected a JSON object, got {type(data).__name__}")

    missing = [
        field
        for field in ("query", "relevant_chunk_ids", "reference_answer")
        if field not in data
    ]
    if missing:
        raise ValueError(f"{context}: missing required field(s): {', '.join(missing)}")

    query = data["query"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"{context}: 'query' must be a non-empty string")
    query = query.strip()

    relevant_ids = data["relevant_chunk_ids"]
    if not isinstance(relevant_ids, list):
        raise ValueError(
            f"{context}: 'relevant_chunk_ids' must be a list, got {type(relevant_ids).__name__}"
        )
    cleaned_ids: List[str] = []
    for idx, chunk_id in enumerate(relevant_ids):
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"{context}: 'relevant_chunk_ids[{idx}]' must be a non-empty string"
            )
        cleaned_ids.append(chunk_id.strip())

    reference_answer = data["reference_answer"]
    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError(f"{context}: 'reference_answer' must be a non-empty string")
    reference_answer = reference_answer.strip()

    return EvaluationExample(
        query=query,
        relevant_chunk_ids=cleaned_ids,
        reference_answer=reference_answer,
    )


def load_dataset(path: Union[str, Path]) -> List[EvaluationExample]:
    """
    Load and validate a JSONL evaluation dataset from disk.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of EvaluationExample instances in file order.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: On malformed JSON, invalid schema, or an empty dataset.
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    examples: List[EvaluationExample] = []
    with open(dataset_path, "r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{dataset_path.name}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc

            examples.append(
                validate_example(parsed, context=f"{dataset_path.name}:{line_number}")
            )

    if not examples:
        raise ValueError(f"Evaluation dataset contains no examples: {dataset_path}")

    return examples
