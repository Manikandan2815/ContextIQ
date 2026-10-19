"""
ContextIQ Backend — Entry Point

Run this file to start the Flask development server:

    python run.py

The server will start on http://localhost:5000 by default.
"""

from dotenv import load_dotenv
from app import create_app

# Load environment variables from .env file (if it exists).
# This must happen BEFORE create_app() so that any config that reads
# os.environ will see the .env values.
load_dotenv()

# Create the Flask application using our factory function.
app = create_app()

if __name__ == "__main__":
    # host="0.0.0.0" makes the server accessible from other machines
    # on the network (useful for testing from a phone or another device).
    # debug=True enables auto-reload on code changes and detailed error pages.
    app.run(host="0.0.0.0", port=5000, debug=True)
