"""Postprocessing for the local RF-DETR ONNX backend.

Pure numpy — no model file, no GPU, no onnxruntime session — so these run
anywhere. They pin the port of rfdetr.models.postprocess.PostProcess: sigmoid,
top-K across the flattened (query x class) cross-product, then normalised
centre-form boxes.
"""

import numpy as np
import pytest

from app import rfdetr_onnx


def logits_for(probs):
    """Inverse sigmoid, so a test can specify the confidences it wants."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)).astype(np.float32)


@pytest.fixture(autouse=True)
def no_class_names(monkeypatch):
    """Default to the sidecar-less case; labels fall back to class_{id}.

    `_names_read` is pinned too so the lookup never falls through to a real
    models/rfdetr/classes.txt on the developer's machine.
    """
    monkeypatch.setattr(rfdetr_onnx, "_class_names", None)
    monkeypatch.setattr(rfdetr_onnx, "_names_read", True)


def test_emits_repo_annotation_shape():
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4]]], dtype=np.float32)   # [1, Q=1, 4]
    logits = logits_for([[[0.9, 0.1]]])                            # [1, Q=1, C=2]

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    assert len(dets) == 1
    assert dets[0] == {
        "class_id": 0,
        "label": "class_0",
        "x_center": 0.5,
        "y_center": 0.5,
        "width": 0.2,
        "height": 0.4,
        "confidence": 0.9,
    }


def test_splits_flat_index_into_query_and_class():
    """topk index i over the Q x C cross-product means query i//C, class i%C."""
    boxes = np.array([[
        [0.25, 0.25, 0.1, 0.1],     # query 0
        [0.75, 0.75, 0.2, 0.2],     # query 1
    ]], dtype=np.float32)
    # Highest score is query 1 / class 2; second is query 0 / class 1.
    logits = logits_for([[
        [0.10, 0.80, 0.05],
        [0.02, 0.03, 0.95],
    ]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    assert [(d["class_id"], d["confidence"]) for d in dets] == [(2, 0.95), (1, 0.8)]
    # The class-2 detection must carry query 1's box, not query 0's.
    assert dets[0]["x_center"] == 0.75 and dets[0]["width"] == 0.2
    assert dets[1]["x_center"] == 0.25 and dets[1]["width"] == 0.1


def test_one_query_can_yield_several_classes():
    """Unlike a per-query argmax head, top-K-flat keeps both surviving classes."""
    boxes = np.array([[[0.5, 0.5, 0.4, 0.4]]], dtype=np.float32)
    logits = logits_for([[[0.9, 0.7, 0.01]]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    assert [d["class_id"] for d in dets] == [0, 1]
    assert all(d["x_center"] == 0.5 for d in dets)


def test_sorted_by_confidence_descending():
    boxes = np.tile(np.array([0.5, 0.5, 0.1, 0.1], dtype=np.float32), (4, 1))[None]
    logits = logits_for([[[0.6], [0.95], [0.7], [0.85]]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    scores = [d["confidence"] for d in dets]
    assert scores == sorted(scores, reverse=True) == [0.95, 0.85, 0.7, 0.6]


def test_threshold_filters():
    boxes = np.tile(np.array([0.5, 0.5, 0.1, 0.1], dtype=np.float32), (3, 1))[None]
    logits = logits_for([[[0.9], [0.4], [0.2]]])

    assert len(rfdetr_onnx.postprocess(boxes, logits, 0.5)) == 1
    assert len(rfdetr_onnx.postprocess(boxes, logits, 0.3)) == 2
    assert len(rfdetr_onnx.postprocess(boxes, logits, 0.1)) == 3


def test_num_select_caps_candidates(monkeypatch):
    """Only the top NUM_SELECT of Q*C are considered, as in PostProcess."""
    monkeypatch.setattr(rfdetr_onnx, "NUM_SELECT", 2)
    boxes = np.tile(np.array([0.5, 0.5, 0.1, 0.1], dtype=np.float32), (4, 1))[None]
    logits = logits_for([[[0.9], [0.8], [0.7], [0.6]]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.1)

    assert [d["confidence"] for d in dets] == [0.9, 0.8]


def test_box_running_off_the_edge_is_cropped_not_shifted():
    # Centre 0.1 with width 0.4 spans [-0.1, 0.3] -> cropped to [0, 0.3].
    boxes = np.array([[[0.1, 0.5, 0.4, 0.2]]], dtype=np.float32)
    logits = logits_for([[[0.9]]])

    d = rfdetr_onnx.postprocess(boxes, logits, 0.5)[0]

    assert d["x_center"] == 0.15
    assert d["width"] == 0.3
    assert d["y_center"] == 0.5 and d["height"] == 0.2       # untouched axis


def test_fully_out_of_frame_box_is_dropped():
    boxes = np.array([[
        [1.6, 0.5, 0.2, 0.2],       # entirely past the right edge
        [0.5, 0.5, 0.2, 0.2],
    ]], dtype=np.float32)
    logits = logits_for([[[0.99], [0.9]]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    assert [d["confidence"] for d in dets] == [0.9]


def test_degenerate_zero_area_box_is_dropped():
    boxes = np.array([[[0.5, 0.5, 0.0, 0.3]]], dtype=np.float32)
    logits = logits_for([[[0.9]]])

    assert rfdetr_onnx.postprocess(boxes, logits, 0.5) == []


def test_accepts_unbatched_arrays():
    """A [Q,4]/[Q,C] pair behaves the same as the batched [1,Q,*] form."""
    boxes = np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
    logits = logits_for([[0.9]])

    dets = rfdetr_onnx.postprocess(boxes, logits, 0.5)

    assert len(dets) == 1 and dets[0]["confidence"] == 0.9


def test_sidecar_class_names_are_used(monkeypatch):
    monkeypatch.setattr(rfdetr_onnx, "_class_names", ["car", "bus", "truck"])
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = logits_for([[[0.1, 0.2, 0.95]]])

    d = rfdetr_onnx.postprocess(boxes, logits, 0.5)[0]

    assert (d["class_id"], d["label"]) == (2, "truck")


def test_class_id_beyond_sidecar_falls_back(monkeypatch):
    """A short classes.txt must not crash or mislabel — index wins."""
    monkeypatch.setattr(rfdetr_onnx, "_class_names", ["car"])
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = logits_for([[[0.1, 0.95]]])

    d = rfdetr_onnx.postprocess(boxes, logits, 0.5)[0]

    assert (d["class_id"], d["label"]) == (1, "class_1")


def test_no_nms_keeps_near_duplicate_boxes():
    """RF-DETR is a set predictor; overlapping queries are kept as-is."""
    boxes = np.array([[
        [0.500, 0.5, 0.2, 0.2],
        [0.501, 0.5, 0.2, 0.2],
    ]], dtype=np.float32)
    logits = logits_for([[[0.9], [0.88]]])

    assert len(rfdetr_onnx.postprocess(boxes, logits, 0.5)) == 2
