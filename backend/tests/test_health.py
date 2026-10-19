"""
Tests for the Health Check Endpoint — GET /api/health

These tests use Flask's built-in test client.  The test client sends
HTTP requests to the app *without* starting a real server, which makes
tests fast and reliable.

How to run:
    cd backend
    python -m pytest tests/ -v
"""

from app import create_app


def test_health_returns_200():
    """The health endpoint should return HTTP 200 (OK)."""
    app = create_app()
    client = app.test_client()

    response = client.get("/api/health")

    assert response.status_code == 200


def test_health_returns_correct_json():
    """The health endpoint should return the expected JSON body."""
    app = create_app()
    client = app.test_client()

    response = client.get("/api/health")
    data = response.get_json()

    assert data["status"] == "ok"
    assert data["service"] == "ContextIQ API"
    assert data["version"] == "0.1.0"


def test_health_content_type_is_json():
    """The response Content-Type should be application/json."""
    app = create_app()
    client = app.test_client()

    response = client.get("/api/health")

    assert response.content_type == "application/json"
