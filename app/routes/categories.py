"""Category (class) read/write."""

from fastapi import APIRouter, BackgroundTasks

from app.formats import get_adapter
from app.models import SetCategoriesRequest
from app.state import state

router = APIRouter()


@router.get("/api/categories")
async def get_categories():
    """Return current categories and the active annotation format."""
    return {"categories": state.categories, "format": state.annotation_format}


@router.post("/api/set-categories")
async def set_categories(req: SetCategoriesRequest, background_tasks: BackgroundTasks):
    """Set class categories; persisted per-format (classes.txt or COCO JSON)."""
    adapter = get_adapter(state)
    adapter.set_categories(req.categories)
    background_tasks.add_task(adapter.flush)
    return {"status": "saved", "count": len(req.categories)}
