"""Auto-Annotator entrypoint.

The application now lives in the ``app`` package (see app/main.py). This shim
preserves ``python server.py`` and ``uvicorn server:app`` for backwards
compatibility.
"""

from app.main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8889)
