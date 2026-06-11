"""Pure coordinate-conversion round-trips (the refactor must preserve these)."""

from app.geometry import (
    coco_bbox_to_internal,
    internal_to_coco_bbox,
    internal_to_yolo_line,
    yolo_line_to_internal,
)
from app.inference import vlm_to_yolo


def test_coco_bbox_to_internal():
    box = coco_bbox_to_internal([10, 20, 30, 40], 120, 80)
    assert box == {
        "x_center": round((10 + 15) / 120, 6),
        "y_center": round((20 + 20) / 80, 6),
        "width": round(30 / 120, 6),
        "height": round(40 / 80, 6),
    }


def test_coco_internal_roundtrip():
    img_w, img_h = 120, 80
    box = coco_bbox_to_internal([10, 20, 30, 40], img_w, img_h)
    ann = {"class_id": 0, **box}
    bbox, area = internal_to_coco_bbox(ann, img_w, img_h)
    assert bbox == [10.0, 20.0, 30.0, 40.0]
    assert area == 1200.0


def test_yolo_line_roundtrip():
    ann = yolo_line_to_internal(["1", "0.5", "0.25", "0.2", "0.4"],
                                {0: "person", 1: "car"})
    assert ann["class_id"] == 1 and ann["label"] == "car"
    assert ann["x_center"] == 0.5 and ann["height"] == 0.4
    assert internal_to_yolo_line(ann) == "1 0.500000 0.250000 0.200000 0.400000"


def test_yolo_line_unknown_class_label():
    ann = yolo_line_to_internal(["7", "0.1", "0.1", "0.1", "0.1"])
    assert ann["label"] == "class_7"


def test_vlm_to_yolo_swaps_and_clamps():
    # x1 > x2 and out-of-range values get swapped + clamped to [0, 1].
    ann = vlm_to_yolo([800, 200, 200, 800])
    assert 0.0 <= ann["x_center"] <= 1.0
    assert ann["width"] == 0.6 and ann["height"] == 0.6
    assert ann["class_id"] == 0
