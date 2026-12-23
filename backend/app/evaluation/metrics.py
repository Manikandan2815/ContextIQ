"""
Evaluation Metrics — ContextIQ (Milestone 7)

Pure, transparent metric functions for retrieval and generation quality:

Retrieval metrics (per answerable query, then averaged):
    - Hit@k          : 1.0 if any relevant chunk is in the top-k, else 0.0.
    - Recall@k       : fraction of relevant chunks found in the top-k.
    - Reciprocal rank: 1 / rank of the first relevant chunk (MRR averages it).

Generation metrics (0.0 to 1.0):
    - Faithfulness        : is the answer supported by the retrieved context?
    - Answer correctness  : does the answer agree with the gold reference?

The preferred generation scorer is an LLM-as-judge via the Groq API
(temperature 0). Because judge calls need an API key and network access, a
deterministic lexical fallback is always available: token-level F1 for answer
correctness, and the fraction of answer tokens supported by context for
faithfulness. Exact refusal answers ("I don't know based on the provided
documents.") are treated as faithful.
"""

from collections import Counter
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from app.generation import UNKNOWN_ANSWER, get_groq_client, get_groq_model


DEFAULT_JUDGE_TEMPERATURE = 0.0

JUDGE_SYSTEM_INSTRUCTION = (
    "You are a strict evaluator of Retrieval-Augmented Generation answers. "
    "Score the candidate answer on two dimensions between 0.0 and 1.0. "
    "faithfulness: every factual claim in the candidate answer must be supported "
    "by the provided context passages; penalize unsupported or invented claims. "
    "answer_correctness: how well the candidate answer agrees with the reference "
    "answer. A refusal that matches the expected fallback when the context lacks "
    "the answer is faithful and correct. "
    "Respond with ONLY a JSON object with keys: faithfulness (number), "
    "answer_correctness (number), rationale (string)."
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


# ============================================================================
# Retrieval metrics
# ============================================================================

def _clean_id_list(values: Sequence[str], name: str) -> List[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of chunk IDs")
    return list(values)


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got: {k}")
    return k


def hit_at_k(
    relevant_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """
    Return 1.0 if at least one relevant chunk appears in the top-k results.
    Returns 0.0 for unanswerable queries (empty relevant list) or no hit.
    """
    _validate_k(k)
    relevant = set(_clean_id_list(relevant_chunk_ids, "relevant_chunk_ids"))
    retrieved = _clean_id_list(retrieved_chunk_ids, "retrieved_chunk_ids")[:k]
    if not relevant:
        return 0.0
    return 1.0 if any(chunk_id in relevant for chunk_id in retrieved) else 0.0


def recall_at_k(
    relevant_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """
    Fraction of all relevant chunks that appear in the top-k retrieved results.
    Returns 0.0 for unanswerable queries (empty relevant list).
    """
    _validate_k(k)
    relevant = set(_clean_id_list(relevant_chunk_ids, "relevant_chunk_ids"))
    retrieved = _clean_id_list(retrieved_chunk_ids, "retrieved_chunk_ids")[:k]
    if not relevant:
        return 0.0
    found = len(relevant.intersection(retrieved))
    return found / len(relevant)


def reciprocal_rank(
    relevant_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
) -> float:
    """
    Reciprocal rank of the first relevant chunk in the ranked result list.

    Returns 1.0 if the first relevant chunk is ranked first, 0.5 if ranked
    second, 0.0 if no relevant chunk is present or the query is unanswerable.
    """
    relevant = set(_clean_id_list(relevant_chunk_ids, "relevant_chunk_ids"))
    retrieved = _clean_id_list(retrieved_chunk_ids, "retrieved_chunk_ids")
    if not relevant:
        return 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Mean of per-query reciprocal ranks (0.0 if no queries)."""
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


# ============================================================================
# Lexical generation metrics (deterministic fallback)
# ============================================================================

def tokenize(text: str) -> List[str]:
    """Lowercase and split text into alphanumeric word tokens."""
    return _TOKEN_PATTERN.findall(text.lower())


def normalize_answer(text: str) -> str:
    """Normalize an answer for refusal comparison (case/punctuation tolerant)."""
    return " ".join(tokenize(text))


def is_refusal_answer(text: str) -> bool:
    """True when text matches the standard unsupported-question refusal."""
    return normalize_answer(text) == normalize_answer(UNKNOWN_ANSWER)


def token_f1(candidate: str, reference: str) -> float:
    """
    Token-level F1 between candidate and reference strings using token multisets.

    Returns 1.0 when both strings contain no tokens, 0.0 if only one is empty.
    """
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens and not reference_tokens:
        return 1.0
    if not candidate_tokens or not reference_tokens:
        return 0.0

    overlap = sum((Counter(candidate_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def lexical_faithfulness(answer: str, context_texts: Sequence[str]) -> float:
    """
    Fraction of answer tokens that appear in the retrieved context.

    An exact refusal answer is treated as faithful (1.0) because refusing to
    answer from missing context is the desired grounded behavior.
    """
    if is_refusal_answer(answer):
        return 1.0

    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0

    context_tokens = set()
    for context in context_texts:
        context_tokens.update(tokenize(str(context)))

    supported = sum(1 for token in answer_tokens if token in context_tokens)
    return supported / len(answer_tokens)


# ============================================================================
# LLM-as-judge generation metrics (Groq, temperature 0)
# ============================================================================

def build_judge_prompt(
    question: str,
    answer: str,
    reference_answer: str,
    context_texts: Sequence[str],
) -> str:
    """Build the user prompt sent to the LLM judge."""
    numbered_context = "\n\n".join(
        f"[{idx}] {text}" for idx, text in enumerate(context_texts, start=1)
    ) or "(No context retrieved)"
    return (
        f"Question:\n{question}\n\n"
        f"Context passages:\n{numbered_context}\n\n"
        f"Reference answer:\n{reference_answer}\n\n"
        f"Candidate answer:\n{answer}\n\n"
        "Return the JSON scores now."
    )


def parse_judge_response(raw_text: str) -> Dict[str, Any]:
    """
    Parse the judge's JSON reply and validate score fields.

    Tolerates surrounding markdown code fences. Raises ValueError if the
    response is not valid JSON or is missing/invalid score fields.
    """
    text = (raw_text or "").strip()
    if text.startswith("```"):
        # Remove leading ``` or ```json fence and trailing ```
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge response is not valid JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Judge response must be a JSON object")

    scores: Dict[str, Any] = {}
    for field in ("faithfulness", "answer_correctness"):
        value = parsed.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Judge response field '{field}' must be a number")
        numeric = float(value)
        if not 0.0 <= numeric <= 1.0:
            raise ValueError(f"Judge response field '{field}' must be between 0.0 and 1.0")
        scores[field] = numeric

    rationale = parsed.get("rationale", "")
    scores["rationale"] = str(rationale)
    return scores


def get_judge_model(model: Optional[str] = None) -> str:
    """Return explicit model, else GROQ_JUDGE_MODEL, else GROQ_MODEL default."""
    if model and model.strip():
        return model.strip()
    env_model = os.getenv("GROQ_JUDGE_MODEL", "").strip()
    return env_model if env_model else get_groq_model()


def judge_with_groq(
    question: str,
    answer: str,
    reference_answer: str,
    context_texts: Sequence[str],
    client: Optional[Any] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_JUDGE_TEMPERATURE,
) -> Dict[str, Any]:
    """
    Score faithfulness and answer correctness using Groq as an LLM judge.

    Raises RuntimeError on API/response failures and ValueError on unparseable
    judge output. Callers that want graceful degradation should use
    ``score_generation()`` instead.
    """
    groq_client = client if client is not None else get_groq_client()
    model_name = get_judge_model(model)

    try:
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": build_judge_prompt(
                        question, answer, reference_answer, context_texts
                    ),
                },
            ],
            temperature=temperature,
        )
    except Exception as exc:
        raise RuntimeError(f"Groq judge API request failed: {exc}") from exc

    choices = getattr(response, "choices", None)
    if not choices:
        raise RuntimeError("Groq judge API returned no completion choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not content or not content.strip():
        raise RuntimeError("Groq judge API returned an empty response")

    scores = parse_judge_response(content)
    scores["judge"] = "groq"
    scores["judge_model"] = model_name
    return scores


def lexical_generation_scores(
    answer: str,
    reference_answer: str,
    context_texts: Sequence[str],
) -> Dict[str, Any]:
    """Deterministic offline generation scores."""
    return {
        "faithfulness": lexical_faithfulness(answer, context_texts),
        "answer_correctness": token_f1(answer, reference_answer),
        "rationale": "Deterministic lexical fallback (token overlap).",
        "judge": "lexical_fallback",
    }


def score_generation(
    question: str,
    answer: str,
    reference_answer: str,
    context_texts: Sequence[str],
    client: Optional[Any] = None,
    model: Optional[str] = None,
    use_llm_judge: bool = True,
) -> Dict[str, Any]:
    """
    Compute generation scores, trying the Groq LLM judge when enabled.

    If LLM judging is disabled, or if the judge call/parse fails (for example
    missing GROQ_API_KEY or offline environment), falls back to deterministic
    lexical scores. The returned dict's ``judge`` field indicates which path
    was used; ``judge_error`` records why the judge was skipped/failed.
    """
    if not use_llm_judge:
        return lexical_generation_scores(answer, reference_answer, context_texts)

    try:
        return judge_with_groq(
            question=question,
            answer=answer,
            reference_answer=reference_answer,
            context_texts=context_texts,
            client=client,
            model=model,
        )
    except Exception as exc:
        fallback = lexical_generation_scores(answer, reference_answer, context_texts)
        fallback["judge_error"] = str(exc)
        return fallback
