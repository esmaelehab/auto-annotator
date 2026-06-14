"""SAM 3 point-prompt endpoints.

Encoder (embedding) runs in the background on image open; the decoder runs per
click using the cached embedding, so clicks return a bbox near-instantly.
"""

from fastapi import APIRouter, HTTPException

from app import sam
from app.models import SamEmbedRequest, SamPointRequest
from app.state import state

router = APIRouter()


def _image_path(filename: str):
    if state.image_dir is None:
        raise HTTPException(400, "No directory loaded")
    p = state.image_dir / filename
    if not p.exists():
        raise HTTPException(404, "Image not found")
    return str(p)


@router.get("/api/sam/status")
async def sam_status(filename: str | None = None):
    return sam.status(filename)


@router.post("/api/sam/embed")
async def sam_embed(req: SamEmbedRequest):
    """Pre-compute (and cache) the image embedding — the expensive encoder pass."""
    ok, reason = sam.importable()
    if not ok:
        return {"status": "unavailable", "reason": reason}
    path = _image_path(req.filename)
    try:
        w, h = await sam.embed(req.filename, path)
        return {"status": "ready", "width": w, "height": h}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"SAM embed failed: {e}")


@router.post("/api/sam/point")
async def sam_point(req: SamPointRequest):
    """Decode a mask from point prompts and return its bounding box (normalized)."""
    ok, reason = sam.importable()
    if not ok:
        raise HTTPException(503, f"SAM unavailable: {reason}")
    if not req.points:
        raise HTTPException(400, "No points provided")
    path = _image_path(req.filename)
    multimask = req.multimask if req.multimask is not None else sam.MULTIMASK_DEFAULT
    try:
        box, score = await sam.predict(
            req.filename, path, req.points, req.labels, multimask
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"SAM predict failed: {e}")
    return {"box": box, "score": score, "seq": req.seq}
