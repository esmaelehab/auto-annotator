"""YOLO file and classes.txt I/O round-trips."""

from app.formats.yolo import (
    load_classes_file,
    load_yolo_file,
    write_classes_file,
    write_yolo_file,
)


def test_yolo_file_roundtrip(tmp_path):
    anns = [
        {"class_id": 0, "label": "person", "x_center": 0.5,
         "y_center": 0.5, "width": 0.2, "height": 0.4},
        {"class_id": 2, "label": "x", "x_center": 0.1,
         "y_center": 0.2, "width": 0.3, "height": 0.4},
    ]
    p = tmp_path / "a.txt"
    write_yolo_file(p, anns)
    loaded = load_yolo_file(p, {0: "person", 2: "dog"})
    assert [a["class_id"] for a in loaded] == [0, 2]
    assert loaded[1]["label"] == "dog"
    assert loaded[0]["x_center"] == 0.5 and loaded[0]["height"] == 0.4


def test_classes_file_gap_fill(tmp_path):
    p = tmp_path / "classes.txt"
    # ids 0 and 2 present, 1 missing -> gap filled with class_1
    write_classes_file(p, [{"id": 0, "name": "person"}, {"id": 2, "name": "car"}])
    cats = load_classes_file(p)
    assert [c["name"] for c in cats] == ["person", "class_1", "car"]
    assert [c["id"] for c in cats] == [0, 1, 2]
