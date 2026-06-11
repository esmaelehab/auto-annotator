"""Common interface for annotation-format adapters.

Routes call these methods instead of branching on ``state.annotation_format``
inline. Each adapter owns the on-disk representation for one format while
sharing the file-move/delete plumbing implemented here.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from app.state import AppState


class FormatAdapter(ABC):
    def __init__(self, state: AppState):
        self.state = state

    # ── format-specific operations ─────────────────────────────────────────

    @abstractmethod
    def load(self, dir_path: Path, image_dir: Path, images: list[str],
             coco_path: str = None) -> None:
        """Populate state.annotations / state.categories (and COCO structures).

        ``coco_path`` is an optional explicit annotation-file path; formats that
        don't use it (YOLO) ignore it.
        """

    @abstractmethod
    def save(self, filename: str) -> None:
        """Persist the current annotations for ``filename`` to disk."""

    @abstractmethod
    def delete_image(self, filename: str) -> list[str]:
        """Remove an image (and its annotations) from disk and state.

        Returns the list of deleted file paths.
        """

    @abstractmethod
    def move_image(self, filename: str, target_dir: Path) -> None:
        """Move an image (and its annotations) into another dataset."""

    @abstractmethod
    def persist_inference(self, results: dict) -> None:
        """Merge inference results into state and write them to disk."""

    @abstractmethod
    def set_categories(self, categories: list[dict]) -> None:
        """Persist category definitions for this format."""

    def flush(self) -> None:
        """Persist any deferred writes. No-op for formats that write eagerly."""

    # ── shared helpers ─────────────────────────────────────────────────────

    def _delete_image_and_label(self, filename: str) -> list[str]:
        """Delete the image file and any sibling YOLO ``.txt``; return paths."""
        from app.paths import label_path_for

        deleted = []
        img_path = self.state.image_dir / filename
        if img_path.exists():
            img_path.unlink()
            deleted.append(str(img_path))

        label_path = label_path_for(self.state.image_dir, filename)
        if label_path.exists():
            label_path.unlink()
            deleted.append(str(label_path))
        return deleted

    def _move_image_file(self, filename: str, target_dir: Path) -> Path:
        """Move the image file into ``target_dir/images``; return the new path."""
        import shutil

        target_images = target_dir / "images"
        target_labels = target_dir / "labels"
        target_images.mkdir(parents=True, exist_ok=True)
        target_labels.mkdir(parents=True, exist_ok=True)

        target_img_path = target_images / filename
        shutil.move(str(self.state.image_dir / filename), str(target_img_path))
        return target_img_path

    def _remove_from_state(self, filename: str) -> None:
        if filename in self.state.image_list:
            self.state.image_list.remove(filename)
        self.state.annotations.pop(filename, None)

    def _relabel_annotations(self) -> None:
        """Refresh annotation labels from the current categories."""
        cat_map = {c["id"]: c["name"] for c in self.state.categories}
        for anns in self.state.annotations.values():
            for ann in anns:
                if ann["class_id"] in cat_map:
                    ann["label"] = cat_map[ann["class_id"]]
