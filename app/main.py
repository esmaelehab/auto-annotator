"""FastAPI application wiring."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes import annotations, categories, directory, sam
from app.routes import inference as inference_routes

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Auto-Annotator")


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    """Always revalidate the SPA + its ES modules so restarts/edits show up
    without a manual hard-refresh."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache, max-age=0"
    return resp


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(directory.router)
app.include_router(annotations.router)
app.include_router(categories.router)
app.include_router(inference_routes.router)
app.include_router(sam.router)
