"""
Auto-Annotator Server - FastAPI backend for annotation tool.
Supports both YOLO (fast) and VLM (flexible) backends.
Supports both YOLO and COCO annotation formats.
"""

import asyncio
import json
import uuid
import shutil
from pathlib import Path
from typing import Literal, Optional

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
    "annotations": {},  # {filename: [{class_id, label, x_center, y_center, width, height}]}
    "jobs": {},  # {job_id: {"status", "progress", "total", "prompt", "backend"}}
    "annotation_format": "yolo",  # "yolo" or "coco"
    "categories": [],  # [{"id": 0, "name": "person"}, ...]
    "coco_data": None,  # full parsed COCO JSON (for write-back)
    "coco_path": None,  # path to the loaded COCO json
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ── Models ───────────────────────────────────────────────────────────────────

class LoadDirRequest(BaseModel):
    path: str
    annotation_format: Optional[str] = None  # "yolo", "coco", "auto", or None for auto-detect

class InferRequest(BaseModel):
    prompt: str = ""
    batch_size: int = 8
    backend: Literal["yolo", "vlm"] = "yolo"
    conf_threshold: float = 0.25

class SaveAnnotationsRequest(BaseModel):
    annotations: list[dict]

class SetCategoriesRequest(BaseModel):
    categories: list[dict]

class MoveFileRequest(BaseModel):
    filename: str
    target_dir: str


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
    print(f"Loading directory: {req.path}")
    dir_path = Path(req.path)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(400, f"Directory not found: {req.path}")

    # Auto-detect: if dir has images/ subfolder, use that
    images_subdir = dir_path / "images"
    image_dir = images_subdir if images_subdir.is_dir() else dir_path

    # Try to find images in the selected directory
    def get_images(d):
        return sorted(
            f.name for f in d.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )

    images = get_images(image_dir)

    # If no images found, look for the first subdirectory that has images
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

    state["image_dir"] = image_dir
    state["image_list"] = images
    print(f"Final image directory: {image_dir} (Count: {len(images)})")

    # ── Detect annotation format ────────────────────────────────────────
    detected_format = detect_annotation_format(dir_path, image_dir)
    # Only override auto-detect if user explicitly chose yolo or coco (not "auto" or None)
    if req.annotation_format and req.annotation_format != "auto":
        chosen_format = req.annotation_format
    else:
        chosen_format = detected_format
    state["annotation_format"] = chosen_format
    print(f"Annotation format: {chosen_format} (detected: {detected_format}, requested: {req.annotation_format})")

    # ── Load annotations based on format ────────────────────────────────
    state["annotations"] = {}
    state["categories"] = []
    state["coco_data"] = None
    state["coco_path"] = None

    if chosen_format == "coco":
        coco_path = find_coco_file(dir_path)
        if coco_path:
            load_coco_annotations(coco_path, image_dir, images)
        else:
            # No COCO file found, initialize empty
            for img_name in images:
                state["annotations"][img_name] = []
    else:
        # YOLO format
        load_yolo_annotations(dir_path, image_dir, images)

    return {
        "count": len(images),
        "images": images,
        "annotation_format": state["annotation_format"],
        "categories": state["categories"],
    }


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


@app.delete("/api/image/{filename}")
async def delete_image(filename: str):
    """Delete an image and its corresponding label file from disk and state."""
    if state["image_dir"] is None:
        raise HTTPException(400, "No directory loaded")
    if filename not in state["image_list"]:
        raise HTTPException(404, "Image not in loaded list")

    image_dir = state["image_dir"]
    img_path = image_dir / filename

    # Determine labels dir
    if image_dir.name == "images":
        labels_dir = image_dir.parent / "labels"
    else:
        labels_dir = image_dir / "labels"
    label_path = labels_dir / (Path(filename).stem + ".txt")

    # Delete files from disk
    deleted = []
    if img_path.exists():
        img_path.unlink()
        deleted.append(str(img_path))
    if label_path.exists():
        label_path.unlink()
        deleted.append(str(label_path))

    # Remove from in-memory state
    state["image_list"].remove(filename)
    state["annotations"].pop(filename, None)

    # For COCO format, also remove from coco_data and save
    if state["annotation_format"] == "coco" and state["coco_data"]:
        coco_images = state["coco_data"].get("images", [])
        img_id = None
        for i, img_info in enumerate(coco_images):
            if Path(img_info["file_name"]).name == filename:
                img_id = img_info["id"]
                coco_images.pop(i)
                break
        if img_id is not None:
            state["coco_data"]["annotations"] = [
                a for a in state["coco_data"].get("annotations", [])
                if a["image_id"] != img_id
            ]
            save_coco_to_disk()

    print(f"Deleted image: {filename} (files: {deleted})")
    return {
        "status": "deleted",
        "deleted_files": deleted,
        "remaining": len(state["image_list"]),
    }


@app.get("/api/annotation-counts")
async def get_annotation_counts():
    """Return annotation count per image for quick overview."""
    counts = {fn: len(anns) for fn, anns in state["annotations"].items()}
    total_annotated = sum(1 for c in counts.values() if c > 0)
    return {"counts": counts, "total_annotated": total_annotated, "total_images": len(state["image_list"])}


@app.put("/api/annotations/{filename}")
async def save_annotations(filename: str, req: SaveAnnotationsRequest):
    state["annotations"][filename] = req.annotations

    # Save to disk based on format
    if state["image_dir"]:
        if state["annotation_format"] == "coco":
            save_coco_to_disk()
        else:
            save_yolo_annotation(filename)

    return {"status": "saved", "count": len(req.annotations)}


@app.get("/api/categories")
async def get_categories():
    """Return current categories."""
    return {"categories": state["categories"], "format": state["annotation_format"]}


@app.post("/api/move-file")
async def move_file(req: MoveFileRequest):
    """Move image and its YOLO label to a target directory."""
    if not state["image_dir"]:
        raise HTTPException(400, "No directory loaded")
        
    img_path = state["image_dir"] / req.filename
    if not img_path.exists():
        raise HTTPException(404, "Image not found")
        
    target_base = Path(req.target_dir)
    target_images = target_base / "images"
    target_labels = target_base / "labels"
    
    try:
        # Create target directories if they don't exist
        target_images.mkdir(parents=True, exist_ok=True)
        target_labels.mkdir(parents=True, exist_ok=True)
        
        # Move image
        target_img_path = target_images / req.filename
        shutil.move(str(img_path), str(target_img_path))
        
        # Move YOLO label if applicable
        if state["annotation_format"] == "yolo":
            d = state["image_dir"]
            labels_dir = d.parent / "labels" if d.name == "images" else d / "labels"
            label_file = labels_dir / (Path(req.filename).stem + ".txt")
            
            if label_file.exists():
                target_label_path = target_labels / label_file.name
                shutil.move(str(label_file), str(target_label_path))
                
        # Remove from state
        if req.filename in state["image_list"]:
            state["image_list"].remove(req.filename)
        if req.filename in state["annotations"]:
            del state["annotations"][req.filename]
            
        return {"status": "success", "moved": req.filename}
    except Exception as e:
        raise HTTPException(500, f"Move failed: {str(e)}")


@app.post("/api/set-categories")
async def set_categories(req: SetCategoriesRequest):
    """Set class categories. For YOLO, also writes classes.txt."""
    state["categories"] = req.categories

    if state["annotation_format"] == "yolo" and state["image_dir"]:
        d = state["image_dir"]
        labels_dir = d.parent / "labels" if d.name == "images" else d / "labels"
        labels_dir.mkdir(exist_ok=True)
        write_classes_file(labels_dir / "classes.txt", req.categories)

    # Update labels in existing annotations to reflect new category names
    cat_map = {c["id"]: c["name"] for c in req.categories}
    for filename, anns in state["annotations"].items():
        for ann in anns:
            if ann["class_id"] in cat_map:
                ann["label"] = cat_map[ann["class_id"]]

    return {"status": "saved", "count": len(req.categories)}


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
                # Resolve labels from categories
                cat_map = {c["id"]: c["name"] for c in state["categories"]}
                for ann in anns:
                    if ann["class_id"] in cat_map:
                        ann["label"] = cat_map[ann["class_id"]]
                state["annotations"][filename] = anns
                label_file = labels_dir / (Path(filename).stem + ".txt")
                write_yolo_file(label_file, anns)

        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


# ── Format Detection ────────────────────────────────────────────────────────

def detect_annotation_format(dir_path: Path, image_dir: Path) -> str:
    """Auto-detect annotation format from directory contents."""
    # Check for COCO JSON files (prefer modified over original)
    coco_file = find_coco_file(dir_path)
    has_coco = coco_file is not None

    # Check for YOLO labels
    if image_dir.name == "images":
        labels_dir = image_dir.parent / "labels"
    else:
        labels_dir = dir_path / "labels"
    has_yolo = labels_dir.is_dir() and any(labels_dir.glob("*.txt"))

    if has_coco and not has_yolo:
        return "coco"
    elif has_yolo and not has_coco:
        return "yolo"
    elif has_coco and has_yolo:
        # Both exist — default to COCO (user can override)
        return "coco"
    else:
        return "yolo"  # default


def find_coco_file(dir_path: Path) -> Optional[Path]:
    """Find the best COCO JSON file to load.
    Priority: modified.json > original .coco.json
    """
    # Look for modified file first (this is the latest truth)
    modified_files = list(dir_path.glob("*coco.modified.json"))
    if modified_files:
        return modified_files[0]

    # Then look for original COCO files
    coco_files = list(dir_path.glob("*coco.json"))
    # Exclude modified files from this search (shouldn't happen but be safe)
    coco_files = [f for f in coco_files if "modified" not in f.name]
    if coco_files:
        return coco_files[0]

    return None


# ── COCO I/O ────────────────────────────────────────────────────────────────

def load_coco_annotations(coco_path: Path, image_dir: Path, image_list: list[str]):
    """Load COCO JSON and populate state."""
    print(f"Loading COCO annotations from: {coco_path}")
    with open(coco_path) as f:
        coco_data = json.load(f)

    state["coco_data"] = coco_data
    state["coco_path"] = coco_path

    # Build category map
    categories = coco_data.get("categories", [])
    state["categories"] = categories
    cat_map = {c["id"]: c["name"] for c in categories}

    # Build image lookup: image_id → image_info
    image_lookup = {}
    for img_info in coco_data.get("images", []):
        image_lookup[img_info["id"]] = img_info

    # Build filename → image_id mapping (handle relative paths in file_name)
    filename_to_id = {}
    id_to_filename = {}
    for img_info in coco_data.get("images", []):
        # COCO file_name may be "images/foo.jpg" or just "foo.jpg"
        basename = Path(img_info["file_name"]).name
        filename_to_id[basename] = img_info["id"]
        id_to_filename[img_info["id"]] = basename

    # Debug: print sample filenames for matching diagnosis
    coco_basenames = list(filename_to_id.keys())[:5]
    disk_basenames = image_list[:5]
    print(f"[COCO DEBUG] COCO JSON has {len(filename_to_id)} image entries")
    print(f"[COCO DEBUG] Sample COCO basenames: {coco_basenames}")
    print(f"[COCO DEBUG] Disk image basenames:  {disk_basenames}")
    print(f"[COCO DEBUG] Total annotations in JSON: {len(coco_data.get('annotations', []))}")

    # Group annotations by image_id
    anns_by_image_id = {}
    for ann in coco_data.get("annotations", []):
        img_id = ann["image_id"]
        if img_id not in anns_by_image_id:
            anns_by_image_id[img_id] = []
        anns_by_image_id[img_id].append(ann)

    print(f"[COCO DEBUG] Images with annotations: {len(anns_by_image_id)}")

    # Convert to internal format
    matched = 0
    missed = 0
    for img_name in image_list:
        img_id = filename_to_id.get(img_name)
        if img_id is None:
            state["annotations"][img_name] = []
            missed += 1
            continue

        matched += 1
        img_info = image_lookup.get(img_id, {})
        img_w = img_info.get("width", 1920)
        img_h = img_info.get("height", 1080)

        coco_anns = anns_by_image_id.get(img_id, [])
        internal_anns = []
        for ann in coco_anns:
            bbox = ann.get("bbox", [0, 0, 0, 0])
            # COCO bbox: [x_topleft, y_topleft, width, height] in pixels
            x, y, w, h = bbox
            internal_anns.append({
                "class_id": ann.get("category_id", 0),
                "label": cat_map.get(ann.get("category_id", 0), f"class_{ann.get('category_id', 0)}"),
                "x_center": round((x + w / 2) / img_w, 6),
                "y_center": round((y + h / 2) / img_h, 6),
                "width": round(w / img_w, 6),
                "height": round(h / img_h, 6),
            })
        state["annotations"][img_name] = internal_anns

    loaded_count = sum(len(v) for v in state["annotations"].values())
    print(f"[COCO DEBUG] Matched: {matched}, Missed: {missed}")
    print(f"Loaded {loaded_count} COCO annotations across {len(image_list)} images")


def save_coco_to_disk():
    """Write current annotations to _annotations.coco.modified.json."""
    if not state["image_dir"]:
        return

    # Determine save path: always write to modified.json in the dataset root
    if state["coco_path"]:
        save_dir = state["coco_path"].parent
    else:
        save_dir = state["image_dir"].parent if state["image_dir"].name == "images" else state["image_dir"]

    save_path = save_dir / "_annotations.coco.modified.json"

    # Build category map
    categories = state["categories"]
    cat_name_map = {c["id"]: c["name"] for c in categories}

    # Build or reuse image info
    # Try to reuse from loaded COCO data
    existing_images = {}
    if state["coco_data"]:
        for img_info in state["coco_data"].get("images", []):
            basename = Path(img_info["file_name"]).name
            existing_images[basename] = img_info

    images_list = []
    image_id_counter = 1
    filename_to_id = {}

    for img_name in state["image_list"]:
        if img_name in existing_images:
            img_info = existing_images[img_name]
        else:
            # Need to determine image dimensions
            img_path = state["image_dir"] / img_name
            w, h = get_image_dimensions(img_path)
            img_info = {
                "id": image_id_counter,
                "file_name": f"images/{img_name}" if state["image_dir"].name == "images" else img_name,
                "width": w,
                "height": h,
            }
        images_list.append(img_info)
        filename_to_id[img_name] = img_info["id"]
        image_id_counter = max(image_id_counter, img_info["id"] + 1)

    # Build annotations list
    annotations_list = []
    ann_id = 1
    for img_name, anns in state["annotations"].items():
        img_id = filename_to_id.get(img_name)
        if img_id is None:
            continue

        # Get image dimensions
        img_info = next((i for i in images_list if i["id"] == img_id), None)
        if not img_info:
            continue
        img_w = img_info["width"]
        img_h = img_info["height"]

        for ann in anns:
            # Convert normalized center format → pixel top-left format
            w_px = ann["width"] * img_w
            h_px = ann["height"] * img_h
            x_px = (ann["x_center"] - ann["width"] / 2) * img_w
            y_px = (ann["y_center"] - ann["height"] / 2) * img_h

            annotations_list.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": ann.get("class_id", 0),
                "bbox": [round(x_px, 1), round(y_px, 1), round(w_px, 1), round(h_px, 1)],
                "area": round(w_px * h_px, 1),
                "iscrowd": 0,
            })
            ann_id += 1

    # Build COCO JSON
    coco_output = {
        "info": {
            "description": "Auto-Annotator export",
            "date_created": str(Path(save_path).stat().st_mtime) if save_path.exists() else "",
        },
        "licenses": [],
        "categories": categories,
        "images": images_list,
        "annotations": annotations_list,
    }

    # Preserve original info if available
    if state["coco_data"] and "info" in state["coco_data"]:
        coco_output["info"] = state["coco_data"]["info"]
        coco_output["info"]["modified_by"] = "auto-annotator"

    with open(save_path, "w") as f:
        json.dump(coco_output, f, indent=2)

    print(f"Saved COCO annotations to: {save_path} ({len(annotations_list)} annotations)")


def get_image_dimensions(img_path: Path) -> tuple[int, int]:
    """Get image width and height without loading full image."""
    try:
        from PIL import Image
        with Image.open(str(img_path)) as img:
            return img.size  # (width, height)
    except Exception:
        return (1920, 1080)  # fallback


# ── YOLO annotation loading ─────────────────────────────────────────────────

def load_yolo_annotations(dir_path: Path, image_dir: Path, images: list[str]):
    """Load YOLO format annotations and classes.txt."""
    # Resolve labels dir
    if image_dir.name == "images":
        labels_dir = image_dir.parent / "labels"
    else:
        labels_dir = dir_path / "labels"

    # Load classes.txt if it exists
    classes_file = labels_dir / "classes.txt"
    if classes_file.exists():
        state["categories"] = load_classes_file(classes_file)
        print(f"Loaded {len(state['categories'])} classes from classes.txt")
    else:
        # Also check parent directory for classes.txt
        alt_classes = dir_path / "classes.txt"
        if alt_classes.exists():
            state["categories"] = load_classes_file(alt_classes)
            print(f"Loaded {len(state['categories'])} classes from classes.txt (root)")
        else:
            state["categories"] = []

    cat_map = {c["id"]: c["name"] for c in state["categories"]}

    # Load annotations
    for img_name in images:
        label_file = labels_dir / (Path(img_name).stem + ".txt")
        if label_file.exists():
            state["annotations"][img_name] = load_yolo_file(label_file, cat_map)
        else:
            state["annotations"][img_name] = []


# ── YOLO file I/O ───────────────────────────────────────────────────────────

def load_yolo_file(path: Path, cat_map: dict = None) -> list[dict]:
    """Load YOLO format annotation file."""
    if cat_map is None:
        cat_map = {c["id"]: c["name"] for c in state.get("categories", [])}

    annotations = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                annotations.append({
                    "class_id": class_id,
                    "label": cat_map.get(class_id, f"class_{class_id}"),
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


def save_yolo_annotation(filename: str):
    """Save a single image's annotations in YOLO format."""
    d = state["image_dir"]
    labels_dir = d.parent / "labels" if d.name == "images" else d / "labels"
    labels_dir.mkdir(exist_ok=True)
    label_file = labels_dir / (Path(filename).stem + ".txt")
    write_yolo_file(label_file, state["annotations"].get(filename, []))


# ── Classes file I/O ────────────────────────────────────────────────────────

def load_classes_file(path: Path) -> list[dict]:
    """Load classes.txt — one class name per line, line number = class_id."""
    categories = []
    with open(path) as f:
        for i, line in enumerate(f):
            name = line.strip()
            if name:
                categories.append({"id": i, "name": name})
    return categories


def write_classes_file(path: Path, categories: list[dict]):
    """Write classes.txt — one class name per line, ordered by id."""
    if not categories:
        return
    max_id = max(c["id"] for c in categories)
    id_to_name = {c["id"]: c["name"] for c in categories}
    with open(path, "w") as f:
        for i in range(max_id + 1):
            f.write(id_to_name.get(i, f"class_{i}") + "\n")


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8889)
