"""
Health Check Route — GET /api/health

This is the simplest possible API endpoint.  Its job is to answer one
question: "Is the backend running?"  Monitoring tools, the frontend,
and developers all use health endpoints to verify connectivity before
doing anything else.

Key concepts:
- Blueprint: a named group of routes that can be registered on a Flask app.
- jsonify(): converts a Python dict into a JSON HTTP response with the
  correct Content-Type header ("application/json").
"""

from flask import Blueprint, jsonify

# Create a blueprint named "health".
# url_prefix="/api" means every route in this blueprint starts with /api.
health_bp = Blueprint("health", __name__, url_prefix="/api")


@health_bp.route("/health", methods=["GET"])
def health_check():
    """
    Return a JSON object confirming the API is alive.

    Response example:
        {
            "status": "ok",
            "service": "ContextIQ API",
            "version": "0.1.0"
        }
    """
    return jsonify({
        "status": "ok",
        "service": "ContextIQ API",
        "version": "0.1.0",
    })
