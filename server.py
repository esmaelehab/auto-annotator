"""
Auto-Annotator Server - FastAPI backend for annotation tool.
Supports both YOLO (fast) and VLM (flexible) backends.
"""

import asyncio
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inference import run_inference, check_backends

app = FastAPI(title="Auto-Annotator")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ── In-memory state ─────────────────────────────────────────────────────────

state = {
    "image_dir": None,
    "image_list": [],
    "annotations": {},  # {filename: [{"class_id":0, "label":"person", "x_center":..., ...}]}
    "jobs": {},  # {job_id: {"status", "progress", "total", "prompt", "backend"}}
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ── Models ───────────────────────────────────────────────────────────────────

class LoadDirRequest(BaseModel):
    path: str

class InferRequest(BaseModel):
    prompt: str = ""
    batch_size: int = 8
    backend: Literal["yolo", "vlm"] = "yolo"
    conf_threshold: float = 0.25

class SaveAnnotationsRequest(BaseModel):
    annotations: list[dict]


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/api/backends")
async def get_backends():
    """Check which backends are available."""
    return await check_backends()


@app.post("/api/load-directory")
async def load_directory(req: LoadDirRequest):
    dir_path = Path(req.path)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(400, f"Directory not found: {req.path}")

    # Auto-detect: if dir has images/ subfolder, use that
    images_subdir = dir_path / "images"
    if images_subdir.is_dir():
        image_dir = images_subdir
    else:
        image_dir = dir_path

    state["image_dir"] = image_dir
    images = sorted(
        f.name for f in image_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    )
    state["image_list"] = images

    # Resolve labels dir: sibling labels/ or parent's labels/
    if image_dir.name == "images":
        labels_dir = image_dir.parent / "labels"
    else:
        labels_dir = dir_path / "labels"
    state["annotations"] = {}
    for img_name in images:
        label_file = labels_dir / (Path(img_name).stem + ".txt")
        if label_file.exists():
            state["annotations"][img_name] = load_yolo_file(label_file)
        else:
            state["annotations"][img_name] = []

    return {"count": len(images), "images": images}


@app.get("/api/image/{filename}")
async def get_image(filename: str):
    if state["image_dir"] is None:
        raise HTTPException(400, "No directory loaded")
    img_path = state["image_dir"] / filename
    if not img_path.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(str(img_path))


@app.get("/api/annotations/{filename}")
async def get_annotations(filename: str):
    return {"annotations": state["annotations"].get(filename, [])}


@app.put("/api/annotations/{filename}")
async def save_annotations(filename: str, req: SaveAnnotationsRequest):
    state["annotations"][filename] = req.annotations

    # Save to disk
    if state["image_dir"]:
        d = state["image_dir"]
        labels_dir = d.parent / "labels" if d.name == "images" else d / "labels"
        labels_dir.mkdir(exist_ok=True)
        label_file = labels_dir / (Path(filename).stem + ".txt")
        write_yolo_file(label_file, req.annotations)

    return {"status": "saved", "count": len(req.annotations)}


@app.post("/api/infer")
async def start_inference(req: InferRequest):
    if not state["image_list"]:
        raise HTTPException(400, "No images loaded")

    job_id = str(uuid.uuid4())[:8]
    state["jobs"][job_id] = {
        "status": "running",
        "progress": 0,
        "total": len(state["image_list"]),
        "prompt": req.prompt,
        "backend": req.backend,
        "conf_threshold": req.conf_threshold,
    }

    asyncio.create_task(_run_inference_job(
        job_id,
        req.prompt,
        req.batch_size,
        req.backend,
        req.conf_threshold,
    ))
    return {"job_id": job_id, "backend": req.backend}


@app.get("/api/infer/status/{job_id}")
async def infer_status(job_id: str):
    job = state["jobs"].get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


# ── Background inference ─────────────────────────────────────────────────────

async def _run_inference_job(
    job_id: str,
    prompt: str,
    batch_size: int,
    backend: str,
    conf_threshold: float,
):
    job = state["jobs"][job_id]
    image_dir = state["image_dir"]

    image_paths = [str(image_dir / name) for name in state["image_list"]]

    def on_progress(done, total):
        job["progress"] = done

    try:
        results = await run_inference(
            image_paths,
            prompt,
            batch_size,
            on_progress,
            backend=backend,
            conf_threshold=conf_threshold,
        )

        # Save inference results (overwrite existing annotations)
        d = image_dir
        labels_dir = d.parent / "labels" if d.name == "images" else d / "labels"
        labels_dir.mkdir(exist_ok=True)
        for filename, anns in results.items():
            if anns:  # Only overwrite if model found something
                state["annotations"][filename] = anns
                label_file = labels_dir / (Path(filename).stem + ".txt")
                write_yolo_file(label_file, anns)

        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


# ── YOLO file I/O ───────────────────────────────────────────────────────────

def load_yolo_file(path: Path) -> list[dict]:
    annotations = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                annotations.append({
                    "class_id": int(parts[0]),
                    "label": "person",
                    "x_center": float(parts[1]),
                    "y_center": float(parts[2]),
                    "width": float(parts[3]),
                    "height": float(parts[4]),
                })
    return annotations


def write_yolo_file(path: Path, annotations: list[dict]):
    with open(path, "w") as f:
        for ann in annotations:
            f.write(
                f"{ann.get('class_id', 0)} "
                f"{ann['x_center']:.6f} "
                f"{ann['y_center']:.6f} "
                f"{ann['width']:.6f} "
                f"{ann['height']:.6f}\n"
            )


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8889)
