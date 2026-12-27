"""
Experiment Results Route — GET /api/experiments

Returns the normalized per-setting summaries from evaluation/experiments.json
(produced by backend/run_experiments.py). Per-query details are omitted so the
UI only receives the compact comparison table.
"""

import json
import os
from pathlib import Path

from flask import Blueprint, jsonify


experiments_bp = Blueprint("experiments", __name__, url_prefix="/api")

DEFAULT_EXPERIMENTS_PATH = (
    Path(__file__).resolve().parents[3] / "evaluation" / "experiments.json"
)

SUMMARY_KEYS = (
    "chunk_size",
    "top_k",
    "rerank",
    "num_chunks",
    "hit_at_k",
    "recall_at_k",
    "mrr",
    "faithfulness",
    "answer_correctness",
    "negative_refusal_accuracy",
    "judge_mode",
)


def get_experiments_path() -> Path:
    """Resolve the experiments results path (env override or project default)."""
    override = os.getenv("EVALUATION_EXPERIMENTS_PATH", "").strip()
    return Path(override) if override else DEFAULT_EXPERIMENTS_PATH


def _normalize_summary(summary: dict) -> dict:
    """Keep only the setting identifiers and metric fields."""
    return {key: summary[key] for key in SUMMARY_KEYS if key in summary}


@experiments_bp.route("/experiments", methods=["GET"])
def list_experiments():
    """Return per-setting experiment summaries or a clear 404."""
    path = get_experiments_path()
    if not path.exists():
        return jsonify({
            "status": "no_results",
            "message": (
                "No experiment results found. Run backend/run_experiments.py "
                "to generate them."
            ),
        }), 404

    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({
            "status": "error",
            "message": f"Failed to read experiment results: {exc}",
        }), 500

    entries = payload.get("experiments", []) if isinstance(payload, dict) else []
    rows = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        summary = entry.get("summary")
        if not isinstance(summary, dict):
            continue
        row = _normalize_summary(summary)
        # Some experiment files only keep setting identifiers on the outer entry.
        for key in ("chunk_size", "top_k", "rerank"):
            if key not in row and key in entry:
                row[key] = entry[key]
        rows.append(row)

    return jsonify({"status": "ok", "rows": rows})
