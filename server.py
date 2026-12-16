"""Compatibility entrypoint.

Historically this file was a Flask server; the project now runs on FastAPI.
Use ``python app.py`` (or ``python server.py``) to start the API and UI.
"""
import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
