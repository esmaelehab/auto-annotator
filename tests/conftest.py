"""Shared fixtures: tiny YOLO/COCO datasets, a TestClient, and state reset."""

import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.state import state


def _png(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (127, 127, 127)).save(path)


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset the shared singleton between tests."""
    state.image_dir = None
    state.image_list = []
    state.annotations = {}
    state.jobs = {}
    state.annotation_format = "yolo"
    state.categories = []
    state.coco_data = None
    state.coco_path = None
    yield


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def yolo_dataset(tmp_path):
    """images/{a,b}.png + labels/{a.txt, classes.txt}. a has one box, b none."""
    root = tmp_path / "yolo_ds"
    _png(root / "images" / "a.png", (120, 80))
    _png(root / "images" / "b.png", (200, 100))
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (labels / "classes.txt").write_text("person\ncar\n")
    return root


@pytest.fixture
def coco_dataset(tmp_path):
    """images/{a,b}.png + _annotations.coco.json. a has one box, b none."""
    root = tmp_path / "coco_ds"
    _png(root / "images" / "a.png", (120, 80))
    _png(root / "images" / "b.png", (200, 100))
    coco = {
        "info": {"description": "fixture"},
        "licenses": [],
        "categories": [{"id": 0, "name": "person"}, {"id": 1, "name": "car"}],
        "images": [
            {"id": 1, "file_name": "images/a.png", "width": 120, "height": 80},
            {"id": 2, "file_name": "images/b.png", "width": 200, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0,
             "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0},
        ],
    }
    (root / "_annotations.coco.json").write_text(json.dumps(coco))
    return root


def read_json(path):
    with open(path) as f:
        return json.load(f)
