"""YOLO format adapter and file I/O."""

import shutil
from pathlib import Path

from app.formats.base import FormatAdapter
from app.geometry import internal_to_yolo_line, yolo_line_to_internal
from app.paths import label_path_for, resolve_labels_dir


# ── file I/O ──────────────────────────────────────────────────────────────────

def load_yolo_file(path: Path, cat_map: dict = None) -> list[dict]:
    """Load a YOLO annotation file into internal format."""
    cat_map = cat_map or {}
    annotations = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                annotations.append(yolo_line_to_internal(parts, cat_map))
    return annotations


def write_yolo_file(path: Path, annotations: list[dict]):
    with open(path, "w") as f:
        for ann in annotations:
            f.write(internal_to_yolo_line(ann) + "\n")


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
    """Write classes.txt — one name per line, ordered by id, gaps filled."""
    if not categories:
        return
    max_id = max(c["id"] for c in categories)
    id_to_name = {c["id"]: c["name"] for c in categories}
    with open(path, "w") as f:
        for i in range(max_id + 1):
            f.write(id_to_name.get(i, f"class_{i}") + "\n")


# ── adapter ─────────────────────────────────────────────────────────────────

class YoloAdapter(FormatAdapter):
    def load(self, dir_path: Path, image_dir: Path, images: list[str],
             coco_path: str = None) -> None:
        labels_dir = resolve_labels_dir(image_dir)

        classes_file = labels_dir / "classes.txt"
        if classes_file.exists():
            self.state.categories = load_classes_file(classes_file)
            print(f"Loaded {len(self.state.categories)} classes from classes.txt")
        else:
            alt_classes = dir_path / "classes.txt"
            if alt_classes.exists():
                self.state.categories = load_classes_file(alt_classes)
                print(f"Loaded {len(self.state.categories)} classes from classes.txt (root)")
            else:
                self.state.categories = []

        cat_map = {c["id"]: c["name"] for c in self.state.categories}
        for img_name in images:
            label_file = labels_dir / (Path(img_name).stem + ".txt")
            if label_file.exists():
                self.state.annotations[img_name] = load_yolo_file(label_file, cat_map)
            else:
                self.state.annotations[img_name] = []

    def save(self, filename: str) -> None:
        labels_dir = resolve_labels_dir(self.state.image_dir)
        labels_dir.mkdir(exist_ok=True)
        label_file = labels_dir / (Path(filename).stem + ".txt")
        write_yolo_file(label_file, self.state.annotations.get(filename, []))

    def delete_image(self, filename: str) -> list[str]:
        deleted = self._delete_image_and_label(filename)
        self._remove_from_state(filename)
        return deleted

    def move_image(self, filename: str, target_dir: Path) -> None:
        self._move_image_file(filename, target_dir)

        label_file = label_path_for(self.state.image_dir, filename)
        if label_file.exists():
            shutil.move(str(label_file), str(target_dir / "labels" / label_file.name))

        self._remove_from_state(filename)

    def persist_inference(self, results: dict) -> None:
        labels_dir = resolve_labels_dir(self.state.image_dir)
        labels_dir.mkdir(exist_ok=True)
        cat_map = {c["id"]: c["name"] for c in self.state.categories}
        for filename, anns in results.items():
            if not anns:  # only overwrite if model found something
                continue
            for ann in anns:
                if ann["class_id"] in cat_map:
                    ann["label"] = cat_map[ann["class_id"]]
            self.state.annotations[filename] = anns
            write_yolo_file(labels_dir / (Path(filename).stem + ".txt"), anns)

    def set_categories(self, categories: list[dict]) -> None:
        self.state.categories = categories
        if self.state.image_dir:
            labels_dir = resolve_labels_dir(self.state.image_dir)
            labels_dir.mkdir(exist_ok=True)
            write_classes_file(labels_dir / "classes.txt", categories)
        self._relabel_annotations()
