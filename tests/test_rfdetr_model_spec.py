"""Graph self-description and optional sidecars for the RF-DETR ONNX backend.

The backend takes a bare .onnx as its only required input, so `_describe` is what
replaces a config file: it decides the input resolution and which output is boxes
vs logits. These tests drive it with duck-typed stand-ins for onnxruntime's
NodeArg, so they need neither onnxruntime nor a model file.
"""

import json

import pytest

from app import rfdetr_onnx


class Arg:
    """Stand-in for onnxruntime's NodeArg (it only exposes .name/.shape here)."""

    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class Sess:
    def __init__(self, inputs, outputs):
        self._inputs, self._outputs = inputs, outputs

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs


def rfdetr_session(res=576, q=300, c=91, names=("dets", "labels")):
    return Sess(
        [Arg("input", [1, 3, res, res])],
        [Arg(names[0], [1, q, 4]), Arg(names[1], [1, q, c])],
    )


# ── the happy path ────────────────────────────────────────────────────────────

def test_reads_shapes_out_of_the_graph():
    spec = rfdetr_onnx._describe(rfdetr_session())

    assert spec == {
        "input": "input",
        "resolution": 576,
        "boxes": "dets",
        "logits": "labels",
        "num_queries": 300,
        "num_classes": 91,
    }


def test_identifies_outputs_by_name_regardless_of_order():
    """rfdetr emits dets before labels; don't depend on that ordering."""
    sess = Sess(
        [Arg("input", [1, 3, 384, 384])],
        [Arg("labels", [1, 300, 5]), Arg("dets", [1, 300, 4])],
    )

    spec = rfdetr_onnx._describe(sess)

    assert (spec["boxes"], spec["logits"], spec["num_classes"]) == ("dets", "labels", 5)


def test_falls_back_to_shape_when_names_differ():
    """A hand-exported graph with other output names still works: boxes end in 4."""
    spec = rfdetr_onnx._describe(rfdetr_session(names=("pred_boxes", "pred_logits")))

    assert spec["boxes"] == "pred_boxes"
    assert spec["logits"] == "pred_logits"


def test_symbolic_dims_are_reported_as_none():
    """Dynamic Q/C are tolerated — the first inference fills them in."""
    sess = Sess(
        [Arg("input", [1, 3, 576, 576])],
        [Arg("dets", [1, "num_queries", 4]), Arg("labels", [1, "num_queries", "nc"])],
    )

    spec = rfdetr_onnx._describe(sess)

    assert spec["num_queries"] is None and spec["num_classes"] is None
    assert spec["resolution"] == 576          # the dim that must be static still is


# ── the graphs we must refuse, with a readable reason ─────────────────────────

def test_rejects_dynamic_input_resolution():
    sess = Sess([Arg("input", [1, 3, "h", "w"])],
                [Arg("dets", [1, 300, 4]), Arg("labels", [1, 300, 91])])

    with pytest.raises(ValueError, match="dynamic input resolution"):
        rfdetr_onnx._describe(sess)


def test_rejects_non_square_input():
    sess = Sess([Arg("input", [1, 3, 576, 640])],
                [Arg("dets", [1, 300, 4]), Arg("labels", [1, 300, 91])])

    with pytest.raises(ValueError, match="square input"):
        rfdetr_onnx._describe(sess)


def test_rejects_a_graph_with_one_output():
    """e.g. a backbone-only export, which rfdetr can also produce."""
    sess = Sess([Arg("input", [1, 3, 576, 576])], [Arg("features", [1, 384, 36, 36])])

    with pytest.raises(ValueError, match="expected >=2 outputs"):
        rfdetr_onnx._describe(sess)


def test_rejects_unidentifiable_outputs():
    sess = Sess([Arg("input", [1, 3, 576, 576])],
                [Arg("a", [1, 300, 7]), Arg("b", [1, 300, 91])])

    with pytest.raises(ValueError, match="could not identify"):
        rfdetr_onnx._describe(sess)


def test_rejects_non_nchw_input():
    sess = Sess([Arg("input", [1, 576, 576])],
                [Arg("dets", [1, 300, 4]), Arg("labels", [1, 300, 91])])

    with pytest.raises(ValueError, match="4-D NCHW"):
        rfdetr_onnx._describe(sess)


# ── optional sidecars ─────────────────────────────────────────────────────────

@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rfdetr_onnx, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(rfdetr_onnx, "_class_names", None)
    monkeypatch.setattr(rfdetr_onnx, "_names_read", False)
    return tmp_path


def test_no_sidecar_means_no_names(model_dir):
    assert rfdetr_onnx.class_names() is None
    assert rfdetr_onnx.label_for(3) == "class_3"


def test_reads_classes_txt(model_dir):
    (model_dir / "classes.txt").write_text("car\nbus\ntruck\n", encoding="utf-8")

    assert rfdetr_onnx.class_names() == ["car", "bus", "truck"]
    assert rfdetr_onnx.label_for(1) == "bus"


def test_metadata_json_wins_over_classes_txt(model_dir):
    (model_dir / "classes.txt").write_text("stale\n", encoding="utf-8")
    (model_dir / "metadata.json").write_text(
        json.dumps({"class_names": ["car", "bus"]}), encoding="utf-8")

    assert rfdetr_onnx.class_names() == ["car", "bus"]


def test_corrupt_metadata_falls_back_to_classes_txt(model_dir):
    (model_dir / "metadata.json").write_text("{not json", encoding="utf-8")
    (model_dir / "classes.txt").write_text("car\nbus\n", encoding="utf-8")

    assert rfdetr_onnx.class_names() == ["car", "bus"]


def test_sidecar_is_read_once(model_dir):
    (model_dir / "classes.txt").write_text("car\n", encoding="utf-8")
    assert rfdetr_onnx.class_names() == ["car"]

    # Editing the file mid-session must not silently change labels.
    (model_dir / "classes.txt").write_text("truck\n", encoding="utf-8")
    assert rfdetr_onnx.class_names() == ["car"]


def test_status_reports_reason_when_model_missing(model_dir, monkeypatch):
    monkeypatch.setattr(rfdetr_onnx, "_MODEL", model_dir / "model.onnx")

    st = rfdetr_onnx.status()

    assert st["available"] is False
    assert "model missing" in st["reason"]
    assert st["model_loaded"] is False


def test_status_is_available_once_the_file_exists(model_dir, monkeypatch):
    """Availability is a file check — the 130 MB model is not loaded to answer it."""
    model = model_dir / "model.onnx"
    model.write_bytes(b"not really onnx, never opened by status()")
    monkeypatch.setattr(rfdetr_onnx, "_MODEL", model)

    st = rfdetr_onnx.status()

    assert st["available"] is True
    assert st["model_loaded"] is False
    assert st["resolution"] is None          # only known after a real load
