"""Directory loading and image serving."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from app.formats import get_adapter
from app.models import LoadDirRequest
from app.paths import detect_annotation_format, get_images
from app.state import state

router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


@router.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@router.post("/api/load-directory")
async def load_directory(req: LoadDirRequest):
    print(f"Loading directory: {req.path}")
    dir_path = Path(req.path)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(400, f"Directory not found: {req.path}")

    # If the dataset has an images/ subfolder, use it.
    images_subdir = dir_path / "images"
    image_dir = images_subdir if images_subdir.is_dir() else dir_path
    images = get_images(image_dir)

    # Fall back to the first subdirectory that contains images.
    if not images:
        print(f"No images in {image_dir}, searching subdirectories...")
        for p in dir_path.rglob("*"):
            if p.is_dir():
                imgs = get_images(p)
                if imgs:
                    print(f"Found {len(imgs)} images in {p}")
                    image_dir = p
                    images = imgs
                    break

    state.image_dir = image_dir
    state.image_list = images
    print(f"Final image directory: {image_dir} (Count: {len(images)})")

    detected_format = detect_annotation_format(dir_path, image_dir)
    if req.annotation_format and req.annotation_format != "auto":
        chosen_format = req.annotation_format
    elif req.coco_path:
        # An explicit COCO JSON path implies COCO format.
        chosen_format = "coco"
    else:
        chosen_format = detected_format
    state.annotation_format = chosen_format
    print(f"Annotation format: {chosen_format} (detected: {detected_format}, "
          f"requested: {req.annotation_format}, coco_path: {req.coco_path})")

    state.reset_dataset()
    get_adapter(state).load(dir_path, image_dir, images, coco_path=req.coco_path or None)

    return {
        "count": len(images),
        "images": images,
        "annotation_format": state.annotation_format,
        "categories": state.categories,
    }


@router.get("/api/image/{filename}")
async def get_image(filename: str):
    if state.image_dir is None:
        raise HTTPException(400, "No directory loaded")
    img_path = state.image_dir / filename
    if not img_path.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(str(img_path))


@router.get("/api/annotation-counts")
async def get_annotation_counts():
    """Return annotation count per image for quick overview."""
    counts = {fn: len(anns) for fn, anns in state.annotations.items()}
    total_annotated = sum(1 for c in counts.values() if c > 0)
    return {
        "counts": counts,
        "total_annotated": total_annotated,
        "total_images": len(state.image_list),
    }
