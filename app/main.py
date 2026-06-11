"""FastAPI application wiring."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes import annotations, categories, directory
from app.routes import inference as inference_routes

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Auto-Annotator")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(directory.router)
app.include_router(annotations.router)
app.include_router(categories.router)
app.include_router(inference_routes.router)
