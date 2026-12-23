"""
Evaluation Results Route — GET /api/evaluation

Returns the latest saved evaluation results JSON produced by
backend/run_evaluation.py. If no results file exists yet, responds with a
clear 404 JSON message. The results path can be overridden with the
EVALUATION_RESULTS_PATH environment variable (useful for tests/deployments).
"""

import json
import os
from pathlib import Path

from flask import Blueprint, jsonify


evaluation_bp = Blueprint("evaluation", __name__, url_prefix="/api")

DEFAULT_RESULTS_PATH = (
    Path(__file__).resolve().parents[3] / "evaluation" / "results" / "metrics.json"
)


def get_results_path() -> Path:
    """Resolve the evaluation results path (env override or project default)."""
    override = os.getenv("EVALUATION_RESULTS_PATH", "").strip()
    return Path(override) if override else DEFAULT_RESULTS_PATH


@evaluation_bp.route("/evaluation", methods=["GET"])
def get_latest_evaluation():
    """Return the latest saved evaluation results or a 404 JSON error."""
    results_path = get_results_path()

    if not results_path.exists():
        return jsonify({
            "status": "no_results",
            "message": (
                "No evaluation results found. Run backend/run_evaluation.py "
                "to generate them."
            ),
        }), 404

    try:
        with open(results_path, "r", encoding="utf-8") as handle:
            results = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({
            "status": "error",
            "message": f"Failed to read evaluation results: {exc}",
        }), 500

    return jsonify({
        "status": "ok",
        "results": results,
    })
