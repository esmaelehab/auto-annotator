"""In-memory application state.

A single shared `state` instance replaces the old global dict in server.py.
Routes and format adapters read/write this object.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AppState:
    image_dir: Optional[Path] = None
    image_list: list = field(default_factory=list)
    # {filename: [{class_id, label, x_center, y_center, width, height}]}
    annotations: dict = field(default_factory=dict)
    # {job_id: {"status", "progress", "total", "prompt", "backend", "conf_threshold"}}
    jobs: dict = field(default_factory=dict)
    annotation_format: str = "yolo"  # "yolo" or "coco"
    categories: list = field(default_factory=list)  # [{"id": 0, "name": "person"}, ...]
    coco_data: Optional[dict] = None  # full parsed COCO JSON (for write-back)
    coco_path: Optional[Path] = None  # path to the loaded COCO json
    coco_modified_path: Optional[Path] = None  # where edits are written

    # Deferred-write bookkeeping for COCO (see CocoAdapter.flush).
    coco_dirty: bool = False                       # source modified file needs writing
    coco_target_docs: dict = field(default_factory=dict)   # {target_path: coco doc}
    coco_target_dirty: set = field(default_factory=set)    # target paths needing writing

    def reset_dataset(self):
        """Clear per-dataset annotation state (kept on every directory load)."""
        self.annotations = {}
        self.categories = []
        self.coco_data = None
        self.coco_path = None
        self.coco_modified_path = None
        self.coco_dirty = False
        self.coco_target_docs = {}
        self.coco_target_dirty = set()


# Shared singleton used across the app.
state = AppState()
