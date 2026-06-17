"""SAM endpoint + helper tests. The real model is mocked, so no GPU/torch."""

import numpy as np

from app import sam


def test_mask_to_norm_box():
    m = np.zeros((80, 120), dtype=bool)
    m[20:61, 10:41] = True  # rows y=20..60, cols x=10..40
    box = sam._mask_to_norm_box(m, 120, 80)
    assert box["width"] == round(31 / 120, 6)    # 40-10+1
    assert box["height"] == round(41 / 80, 6)    # 60-20+1
    assert box["x_center"] == round(25.5 / 120, 6)
    assert box["y_center"] == round(40.5 / 80, 6)


def test_mask_to_norm_box_empty():
    assert sam._mask_to_norm_box(np.zeros((10, 10), bool), 10, 10) is None


def test_onnx_mask_to_norm_box_infers_dims():
    # The ONNX backend derives w/h from the mask shape, but stays call-compatible
    # with the PyTorch (mask, w, h) signature so the dispatcher can re-export it.
    from app import sam_onnx

    m = np.zeros((80, 120), dtype=bool)
    m[20:61, 10:41] = True
    inferred = sam_onnx._mask_to_norm_box(m)
    explicit = sam_onnx._mask_to_norm_box(m, 120, 80)
    assert inferred == explicit
    assert inferred["width"] == round(31 / 120, 6)
    assert inferred["height"] == round(41 / 80, 6)


def test_sam_backend_selected():
    # In the base test env (no onnxruntime/torch) auto-selection falls back to
    # the PyTorch backend; the dispatcher always exposes the full interface.
    assert sam.backend_name in ("sam_onnx", "sam_pytorch")
    for attr in ("importable", "status", "embed", "predict", "clear_cache"):
        assert hasattr(sam, attr)


def test_sam_status_shape(client):
    body = client.get("/api/sam/status").json()
    for k in ("available", "model_loaded", "embedded", "multimask_default"):
        assert k in body


def test_sam_point_unavailable(client, coco_dataset, monkeypatch):
    # When SAM can't be imported, /point returns 503 (and never loads a model).
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    monkeypatch.setattr(sam, "importable", lambda: (False, "torch not installed"))
    r = client.post("/api/sam/point",
                    json={"filename": "a.png", "points": [[0.5, 0.5]], "labels": [1]})
    assert r.status_code == 503


def test_sam_point_returns_box(client, coco_dataset, monkeypatch):
    client.post("/api/load-directory", json={"path": str(coco_dataset)})

    monkeypatch.setattr(sam, "importable", lambda: (True, "ok"))

    async def fake_predict(filename, path, points, labels, multimask):
        # echo enough to prove wiring: one positive point -> a box
        assert points == [[0.5, 0.5]] and labels == [1]
        return {"x_center": 0.5, "y_center": 0.5, "width": 0.2, "height": 0.3}, 0.91

    monkeypatch.setattr(sam, "predict", fake_predict)

    r = client.post("/api/sam/point", json={
        "filename": "a.png", "points": [[0.5, 0.5]], "labels": [1], "seq": 7,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["seq"] == 7
    assert body["score"] == 0.91
    assert body["box"]["width"] == 0.2


def test_sam_point_no_points(client, coco_dataset, monkeypatch):
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    monkeypatch.setattr(sam, "importable", lambda: (True, "ok"))
    r = client.post("/api/sam/point", json={"filename": "a.png", "points": [], "labels": []})
    assert r.status_code == 400


def test_sam_embed(client, coco_dataset, monkeypatch):
    client.post("/api/load-directory", json={"path": str(coco_dataset)})
    monkeypatch.setattr(sam, "importable", lambda: (True, "ok"))

    async def fake_embed(filename, path):
        return (120, 80)

    monkeypatch.setattr(sam, "embed", fake_embed)
    body = client.post("/api/sam/embed", json={"filename": "a.png"}).json()
    assert body["status"] == "ready" and body["width"] == 120
