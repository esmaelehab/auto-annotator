"""Dataset path helpers and annotation-format detection.

Centralizes the labels-dir heuristic that used to be duplicated across six
call sites in server.py, plus COCO file discovery, format auto-detection and
image-dimension reading.
"""

from pathlib import Path
from typing import Optional

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_images(d: Path) -> list[str]:
    """Sorted image filenames directly inside directory ``d``."""
    return sorted(
        f.name for f in d.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_labels_dir(image_dir: Path) -> Path:
    """Standard YOLO labels dir for a given image dir.

    If images live in an ``images/`` subfolder, labels are the sibling
    ``labels/``; otherwise labels are ``<image_dir>/labels``.
    """
    if image_dir.name == "images":
        return image_dir.parent / "labels"
    return image_dir / "labels"


def label_path_for(image_dir: Path, filename: str) -> Path:
    """Path to the YOLO ``.txt`` label for a given image filename."""
    return resolve_labels_dir(image_dir) / (Path(filename).stem + ".txt")


def find_coco_file(dir_path: Path) -> Optional[Path]:
    """Find the best COCO JSON to load.

    Priority: ``*coco.modified.json`` (latest truth) > original ``*coco.json``.
    """
    modified_files = list(dir_path.glob("*coco.modified.json"))
    if modified_files:
        return modified_files[0]

    coco_files = [f for f in dir_path.glob("*coco.json") if "modified" not in f.name]
    if coco_files:
        return coco_files[0]

    return None


def detect_annotation_format(dir_path: Path, image_dir: Path) -> str:
    """Auto-detect "coco" or "yolo" from directory contents."""
    has_coco = find_coco_file(dir_path) is not None

    labels_dir = resolve_labels_dir(image_dir)
    has_yolo = labels_dir.is_dir() and any(labels_dir.glob("*.txt"))

    if has_coco and not has_yolo:
        return "coco"
    if has_yolo and not has_coco:
        return "yolo"
    if has_coco and has_yolo:
        # Both exist — default to COCO (user can override).
        return "coco"
    return "yolo"  # default


def get_image_dimensions(img_path: Path) -> tuple[int, int]:
    """Image (width, height) without loading the full pixel buffer."""
    try:
        from PIL import Image
        with Image.open(str(img_path)) as img:
            return img.size  # (width, height)
    except Exception:
        return (1920, 1080)  # fallback
