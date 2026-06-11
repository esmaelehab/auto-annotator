"""Inference job management and backend status."""

import asyncio
import uuid

from fastapi import APIRouter, HTTPException

from app import inference
from app.formats import get_adapter
from app.models import InferRequest
from app.state import state

router = APIRouter()


@router.get("/api/backends")
async def get_backends():
    """Check which backends are available."""
    return await inference.check_backends()


@router.post("/api/infer")
async def start_inference(req: InferRequest):
    if not state.image_list:
        raise HTTPException(400, "No images loaded")

    job_id = str(uuid.uuid4())[:8]
    state.jobs[job_id] = {
        "status": "running",
        "progress": 0,
        "total": len(state.image_list),
        "prompt": req.prompt,
        "backend": req.backend,
        "conf_threshold": req.conf_threshold,
    }

    asyncio.create_task(_run_inference_job(
        job_id, req.prompt, req.batch_size, req.backend, req.conf_threshold,
    ))
    return {"job_id": job_id, "backend": req.backend}


@router.get("/api/infer/status/{job_id}")
async def infer_status(job_id: str):
    job = state.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


async def _run_inference_job(job_id, prompt, batch_size, backend, conf_threshold):
    job = state.jobs[job_id]
    image_dir = state.image_dir
    image_paths = [str(image_dir / name) for name in state.image_list]

    def on_progress(done, total):
        job["progress"] = done

    try:
        results = await inference.run_inference(
            image_paths, prompt, batch_size, on_progress,
            backend=backend, conf_threshold=conf_threshold,
        )
        adapter = get_adapter(state)
        adapter.persist_inference(results)
        # Write off the event loop (this is already a background job).
        await asyncio.to_thread(adapter.flush)
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
