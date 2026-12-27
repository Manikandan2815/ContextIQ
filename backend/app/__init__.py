"""
ContextIQ Flask Application — App Factory

This module contains the create_app() factory function.
An "app factory" is a function that builds and returns a configured
Flask application instance. This pattern is a Flask best practice because:

1. It keeps the app out of global scope, avoiding import side-effects.
2. It lets us create multiple app instances (e.g. one for tests with
   different config, one for production).
3. It makes the initialisation sequence explicit and readable.
"""

from flask import Flask
from flask_cors import CORS


def create_app():
    """
    Create and configure the Flask application.

    Returns:
        Flask: A fully configured Flask app instance.
    """
    # Create the Flask app.
    # __name__ tells Flask where to find templates and static files
    # (relative to this package).
    app = Flask(__name__)

    # ------------------------------------------------------------------ #
    # CORS (Cross-Origin Resource Sharing)
    # ------------------------------------------------------------------ #
    # During development, the React dev server runs on http://localhost:5173
    # and Flask runs on http://localhost:5000.  These are different
    # "origins" (scheme + host + port).  Browsers block cross-origin
    # requests by default for security.  flask-cors adds the right HTTP
    # headers so the browser allows our frontend to talk to the backend.
    #
    # We restrict CORS to only the frontend origin — not "*" (everything).
    # ------------------------------------------------------------------ #
    CORS(
        app,
        origins=[
            "http://localhost:5173",
            "https://manikandan2815.github.io",
        ],
        allow_private_network=True,
    )

    # ------------------------------------------------------------------ #
    # Register route blueprints
    # ------------------------------------------------------------------ #
    # A "blueprint" is Flask's way of grouping related routes into a
    # reusable module.  We import and register each blueprint here so
    # the app knows about all its endpoints.
    # ------------------------------------------------------------------ #
    from app.routes.api import api_bp
    from app.routes.evaluation import evaluation_bp
    from app.routes.experiments import experiments_bp
    from app.routes.health import health_bp
    app.register_blueprint(health_bp)
    app.register_blueprint(evaluation_bp)
    app.register_blueprint(experiments_bp)
    app.register_blueprint(api_bp)

    return app
