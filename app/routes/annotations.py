"""Annotation read/write, image deletion and moving."""

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.formats import get_adapter
from app.models import MoveFileRequest, SaveAnnotationsRequest
from app.state import state

router = APIRouter()


@router.get("/api/annotations/{filename}")
async def get_annotations(filename: str):
    return {"annotations": state.annotations.get(filename, [])}


@router.put("/api/annotations/{filename}")
async def save_annotations(filename: str, req: SaveAnnotationsRequest,
                           background_tasks: BackgroundTasks):
    state.annotations[filename] = req.annotations
    if state.image_dir:
        adapter = get_adapter(state)
        adapter.save(filename)
        # COCO persists on a background task (off the response path); YOLO's
        # write already happened above and its flush is a no-op.
        background_tasks.add_task(adapter.flush)
    return {"status": "saved", "count": len(req.annotations)}


@router.delete("/api/image/{filename}")
async def delete_image(filename: str, background_tasks: BackgroundTasks):
    """Delete an image and its annotations from disk and state."""
    if state.image_dir is None:
        raise HTTPException(400, "No directory loaded")
    if filename not in state.image_list:
        raise HTTPException(404, "Image not in loaded list")

    adapter = get_adapter(state)
    deleted = adapter.delete_image(filename)
    background_tasks.add_task(adapter.flush)
    print(f"Deleted image: {filename} (files: {deleted})")
    return {
        "status": "deleted",
        "deleted_files": deleted,
        "remaining": len(state.image_list),
    }


@router.post("/api/move-file")
async def move_file(req: MoveFileRequest, background_tasks: BackgroundTasks):
    """Move an image and its annotations to a target dataset directory."""
    if not state.image_dir:
        raise HTTPException(400, "No directory loaded")
    if not (state.image_dir / req.filename).exists():
        raise HTTPException(404, "Image not found")

    try:
        adapter = get_adapter(state)
        adapter.move_image(req.filename, Path(req.target_dir))
        background_tasks.add_task(adapter.flush)
        return {"status": "success", "moved": req.filename}
    except Exception as e:
        raise HTTPException(500, f"Move failed: {str(e)}")
