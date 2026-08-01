"""Endpoint behavior for both formats, including COCO parity features."""

import asyncio
import json

from PIL import Image

from conftest import read_json

from app import inference
from app.routes.inference import _run_inference_job
from app.state import state


# ── loading & detection ───────────────────────────────────────────────────────

def test_load_yolo(client, yolo_dataset):
    r = client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    body = r.json()
    assert body["annotation_format"] == "yolo"
    assert body["count"] == 2
    assert [c["name"] for c in body["categories"]] == ["person", "car"]
    anns = client.get("/api/annotations/a.png").json()["annotations"]
    assert len(anns) == 1 and anns[0]["label"] == "person"
    assert client.get("/api/annotations/b.png").json()["annotations"] == []


def test_load_coco(client, coco_dataset):
    r = client.post("/api/load-directory", json={"path": str(coco_dataset)})
    body = r.json()
    assert body["annotation_format"] == "coco"
    anns = client.get("/api/annotations/a.png").json()["annotations"]
    assert len(anns) == 1
    # bbox [10,20,30,40] on 120x80 -> normalized center
    assert anns[0]["x_center"] == round(25 / 120, 6)
    assert anns[0]["width"] == round(30 / 120, 6)


def test_load_custom_coco_path(client, tmp_path):
    """A COCO JSON can be loaded from a path outside the image directory."""
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    Image.new("RGB", (120, 80), (127, 127, 127)).save(imgs / "a.png")
    Image.new("RGB", (200, 100), (127, 127, 127)).save(imgs / "b.png")

    anns = tmp_path / "anns"
    anns.mkdir()
    custom = anns / "my.coco.json"
    custom.write_text(json.dumps({
        "categories": [{"id": 0, "name": "person"}],
        "images": [
            {"id": 1, "file_name": "a.png", "width": 120, "height": 80},
            {"id": 2, "file_name": "b.png", "width": 200, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0,
             "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0},
        ],
    }))

    r = client.post("/api/load-directory",
                    json={"path": str(imgs), "coco_path": str(custom)})
    body = r.json()
    assert body["annotation_format"] == "coco"  # custom path implies COCO
    assert len(client.get("/api/annotations/a.png").json()["annotations"]) == 1

    # Editing writes '<source>.modified.json' next to the custom JSON (name
    # derived from the source so the split stays identifiable), not in imgs/.
    client.put("/api/annotations/b.png", json={"annotations": [
        {"class_id": 0, "label": "person", "x_center": 0.5,
         "y_center": 0.5, "width": 0.5, "height": 0.5}]})
    assert (anns / "my.coco.modified.json").exists()
    assert not (anns / "_annotations.coco.modified.json").exists()
    assert not (imgs / "_annotations.coco.modified.json").exists()


def test_custom_coco_path_reload_resumes_edits(client, tmp_path):
    """Reloading the same custom path picks up the derived modified file."""
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    Image.new("RGB", (120, 80), (127, 127, 127)).save(imgs / "a.png")
    anns = tmp_path / "anns"
    anns.mkdir()
    custom = anns / "train_detection.enriched.json"
    custom.write_text(json.dumps({
        "categories": [{"id": 0, "name": "person"}],
        "images": [{"id": 1, "file_name": "a.png", "width": 120, "height": 80}],
        "annotations": [],
    }))

    client.post("/api/load-directory", json={"path": str(imgs), "coco_path": str(custom)})
    client.put("/api/annotations/a.png", json={"annotations": [
        {"class_id": 0, "label": "person", "x_center": 0.5,
         "y_center": 0.5, "width": 0.4, "height": 0.4}]})
    assert (anns / "train_detection.enriched.modified.json").exists()

    # Reload the SAME custom path -> should resume from the modified sibling.
    client.post("/api/load-directory", json={"path": str(imgs), "coco_path": str(custom)})
    assert len(client.get("/api/annotations/a.png").json()["annotations"]) == 1


def test_load_explicit_format_override(client, coco_dataset):
    # Force YOLO even though a COCO file exists.
    r = client.post("/api/load-directory",
                    json={"path": str(coco_dataset), "annotation_format": "yolo"})
    assert r.json()["annotation_format"] == "yolo"


def test_annotation_counts(client, yolo_dataset):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    counts = client.get("/api/annotation-counts").json()
    assert counts["total_images"] == 2
    assert counts["total_annotated"] == 1


# ── saving ────────────────────────────────────────────────────────────────────

def test_save_yolo_writes_txt(client, yolo_dataset):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    new = [{"class_id": 1, "label": "car", "x_center": 0.25,
            "y_center": 0.5, "width": 0.1, "height": 0.2}]
    client.put("/api/annotations/b.png", json={"annotations": new})
    txt = (yolo_dataset / "labels" / "b.txt").read_text().strip()
    assert txt == "1 0.250000 0.500000 0.100000 0.200000"


def test_save_coco_writes_modified(client, coco_dataset):
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    new = [{"class_id": 1, "label": "car", "x_center": 0.5,
            "y_center": 0.5, "width": 0.5, "height": 0.5}]
    client.put("/api/annotations/b.png", json={"annotations": new})
    out = read_json(coco_dataset / "_annotations.coco.modified.json")
    b_id = next(i["id"] for i in out["images"] if i["file_name"].endswith("b.png"))
    b_anns = [a for a in out["annotations"] if a["image_id"] == b_id]
    assert len(b_anns) == 1 and b_anns[0]["category_id"] == 1


# ── delete ────────────────────────────────────────────────────────────────────

def test_delete_yolo(client, yolo_dataset):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    r = client.delete("/api/image/a.png")
    assert r.json()["remaining"] == 1
    assert not (yolo_dataset / "images" / "a.png").exists()
    assert not (yolo_dataset / "labels" / "a.txt").exists()


def test_delete_coco_updates_json(client, coco_dataset):
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    client.delete("/api/image/a.png")
    out = read_json(coco_dataset / "_annotations.coco.modified.json")
    assert not any(i["file_name"].endswith("a.png") for i in out["images"])
    assert out["annotations"] == []


# ── categories ────────────────────────────────────────────────────────────────

def test_set_categories_yolo_writes_classes(client, yolo_dataset):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    client.post("/api/set-categories",
                json={"categories": [{"id": 0, "name": "pedestrian"}]})
    assert (yolo_dataset / "labels" / "classes.txt").read_text().strip() == "pedestrian"


def test_set_categories_coco_persists(client, coco_dataset):
    """COCO parity: category edits land in the modified JSON and relabel anns."""
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    cats = [{"id": 0, "name": "pedestrian"}, {"id": 1, "name": "vehicle"}]
    client.post("/api/set-categories", json={"categories": cats})
    out = read_json(coco_dataset / "_annotations.coco.modified.json")
    assert out["categories"] == cats
    anns = client.get("/api/annotations/a.png").json()["annotations"]
    assert anns[0]["label"] == "pedestrian"


# ── move (COCO parity) ─────────────────────────────────────────────────────────

def test_move_yolo(client, yolo_dataset, tmp_path):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    target = tmp_path / "target"
    r = client.post("/api/move-file",
                    json={"filename": "a.png", "target_dir": str(target)})
    assert r.json()["status"] == "success"
    assert (target / "images" / "a.png").exists()
    assert (target / "labels" / "a.txt").exists()
    assert not (yolo_dataset / "images" / "a.png").exists()


def test_move_coco_transfers_record(client, coco_dataset, tmp_path):
    """COCO parity: move transfers image + annotations between datasets."""
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    target = tmp_path / "target"
    client.post("/api/move-file",
                json={"filename": "a.png", "target_dir": str(target)})

    # File physically moved.
    assert (target / "images" / "a.png").exists()
    assert not (coco_dataset / "images" / "a.png").exists()

    # Source modified JSON no longer references a.png.
    src = read_json(coco_dataset / "_annotations.coco.modified.json")
    assert not any(i["file_name"].endswith("a.png") for i in src["images"])

    # Target modified JSON gained a.png and its annotation.
    tgt = read_json(target / "_annotations.coco.modified.json")
    a_imgs = [i for i in tgt["images"] if i["file_name"].endswith("a.png")]
    assert len(a_imgs) == 1
    a_id = a_imgs[0]["id"]
    a_anns = [a for a in tgt["annotations"] if a["image_id"] == a_id]
    assert len(a_anns) == 1 and a_anns[0]["category_id"] == 0
    assert a_anns[0]["bbox"] == [10.0, 20.0, 30.0, 40.0]


# ── inference persistence (COCO parity) ────────────────────────────────────────

def _fake_results(*_args, **_kwargs):
    async def _run():
        return {"a.png": [{"class_id": 0, "label": "class_0", "x_center": 0.5,
                           "y_center": 0.5, "width": 0.2, "height": 0.4}]}
    return _run()


def _seed_job(job_id):
    state.jobs[job_id] = {"status": "running", "progress": 0,
                          "total": len(state.image_list)}


def test_infer_persists_yolo(client, yolo_dataset, monkeypatch):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    monkeypatch.setattr(inference, "run_inference", _fake_results)
    _seed_job("j1")
    asyncio.run(_run_inference_job("j1", "", 8, "yolo", 0.25))
    assert state.jobs["j1"]["status"] == "done"
    assert (yolo_dataset / "labels" / "a.txt").read_text().strip().startswith("0 ")


def test_infer_persists_coco(client, coco_dataset, monkeypatch):
    """COCO parity: inference results are written into the modified JSON."""
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    monkeypatch.setattr(inference, "run_inference", _fake_results)
    _seed_job("j2")
    asyncio.run(_run_inference_job("j2", "", 8, "yolo", 0.25))
    assert state.jobs["j2"]["status"] == "done"
    out = read_json(coco_dataset / "_annotations.coco.modified.json")
    a_id = next(i["id"] for i in out["images"] if i["file_name"].endswith("a.png"))
    a_anns = [a for a in out["annotations"] if a["image_id"] == a_id]
    # one inferred box on 120x80: width 0.2 -> 24px, height 0.4 -> 32px
    assert len(a_anns) == 1
    assert a_anns[0]["bbox"][2] == 24.0 and a_anns[0]["bbox"][3] == 32.0


def test_infer_persists_rfdetr(client, yolo_dataset, monkeypatch):
    """The local ONNX backend routes through the same job/persist plumbing."""
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    monkeypatch.setattr(inference, "run_inference", _fake_results)
    _seed_job("j3")
    asyncio.run(_run_inference_job("j3", "", 8, "rfdetr", 0.5))
    assert state.jobs["j3"]["status"] == "done"
    assert (yolo_dataset / "labels" / "a.txt").read_text().strip().startswith("0 ")


# ── backend discovery ─────────────────────────────────────────────────────────

def test_backends_lists_rfdetr(client):
    """/api/backends must advertise all three backends, offline ones included."""
    body = client.get("/api/backends").json()
    assert set(body) == {"yolo", "vlm", "rfdetr"}
    # The local backend answers without a server; when it can't, it says why.
    assert isinstance(body["rfdetr"]["available"], bool)
    assert body["rfdetr"].get("reason") or body["rfdetr"]["available"]


def test_infer_rejects_unknown_backend(client, yolo_dataset):
    client.post("/api/load-directory", json={"path": str(yolo_dataset)})
    r = client.post("/api/infer", json={"backend": "nope", "prompt": "", "batch_size": 8})
    assert r.status_code == 422
