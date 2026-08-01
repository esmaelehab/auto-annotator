"""RF-DETR ONNX / TensorRT detection backend (lazy-loaded, torch-free).

Runs an exported RF-DETR graph in-process through onnxruntime-gpu. This is the
"no server" auto-annotation path: unlike the Triton backends in
``app/inference.py`` it needs no Docker, no model repository and no network.

    model.onnx
        input  [1, 3, R, R] f32   ImageNet-normalised RGB
          -> dets   [1, Q, 4]     pred_boxes, cxcywh, normalised 0-1
             labels [1, Q, C]     pred_logits, raw (C == num_classes)

**This module deliberately imports nothing but onnxruntime / numpy / Pillow.**
Installing the ``rfdetr`` package pulls in PyTorch, which the server must never
depend on. Consequently the model file is the *only* input: everything the
runtime needs — input resolution, query count Q, class count C, which output is
boxes and which is logits — is read back out of the ONNX graph itself. Any
sidecar metadata is optional and cosmetic (class *names* only). Producing the
.onnx from a .pth is a separate offline step; see
``scripts/export_rfdetr_onnx.py``.

Preprocess (matches ``rfdetr.detr.RFDETR.predict``): RGB, resize to RxR — a
plain **square stretch**, not a letterbox — rescale 1/255, normalise with the
ImageNet mean/std. The resize uses PIL bilinear to match torchvision's
antialiased resize; see ``preprocess`` for why that choice matters.
Postprocess (matches ``rfdetr.models.postprocess.PostProcess``): sigmoid, then
top-K across the flattened (query x class) cross-product, so one query may yield
several detections. Because the resize is a pure stretch, the normalised boxes
map straight onto the original image — no unletterboxing needed.

Execution providers, in order: TensorRT (opt-in, ``RFDETR_TRT=1``) -> CUDA -> CPU.

Environment variables:
    RFDETR_MODEL_DIR    directory holding the model (default ``models/rfdetr``)
    RFDETR_MODEL_FILE   filename within it (default ``model.onnx``)
    RFDETR_TRT          ``1`` to try the TensorRT EP first
    RFDETR_NUM_SELECT   top-K per image before thresholding (default 300)
"""

import asyncio
import importlib.util
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from app.ort_common import preload_cuda_libs

# ── Config ──────────────────────────────────────────────────────────────────
_MODEL_DIR = Path(os.environ.get(
    "RFDETR_MODEL_DIR",
    str(Path(__file__).resolve().parent.parent / "models" / "rfdetr"),
))
_MODEL = _MODEL_DIR / os.environ.get("RFDETR_MODEL_FILE", "model.onnx")
_USE_TRT = os.environ.get("RFDETR_TRT", "0") == "1"
NUM_SELECT = int(os.environ.get("RFDETR_NUM_SELECT", "300"))

# ImageNet statistics — RFDETR.means / RFDETR.stds in rfdetr/detr.py.
MEANS = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STDS = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Lazy-loaded singletons ──────────────────────────────────────────────────
_session = None
_provider = None                   # name of the EP actually in use
_load_error = None
_load_lock = threading.Lock()

_spec = {}                         # graph description, filled by _ensure_loaded
_class_names = None                # optional, cosmetic; None -> "class_{id}"
_names_read = False                # whether the sidecar has been looked for yet

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rfdetr-onnx")


def importable() -> tuple[bool, str]:
    """Whether onnxruntime + the ONNX model file are available (no model load)."""
    if importlib.util.find_spec("onnxruntime") is None:
        return False, "onnxruntime not installed in this interpreter"
    if not _MODEL.exists():
        return False, f"model missing: {_MODEL}"
    return True, "ok"


def _providers():
    import onnxruntime as ort
    avail = set(ort.get_available_providers())
    out = []
    if _USE_TRT and "TensorrtExecutionProvider" in avail:
        out.append(("TensorrtExecutionProvider", {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(_MODEL_DIR / "trt_cache"),
            "trt_timing_cache_enable": True,
        }))
    if "CUDAExecutionProvider" in avail:
        out.append("CUDAExecutionProvider")
    out.append("CPUExecutionProvider")
    return out


def _dim(value):
    """An ONNX shape entry as an int, or None when it is symbolic/dynamic."""
    return value if isinstance(value, int) and value > 0 else None


def _describe(sess) -> dict:
    """Read the graph's own shapes so no sidecar config is needed.

    Returns ``{input, resolution, boxes, logits, num_queries, num_classes}``.
    Raises ValueError with a user-facing message if the graph is not a usable
    RF-DETR export.
    """
    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"expected 1 input, got {len(inputs)}: {[i.name for i in inputs]}")
    ishape = inputs[0].shape
    if len(ishape) != 4:
        raise ValueError(f"expected a 4-D NCHW input, got shape {ishape}")
    h, w = _dim(ishape[2]), _dim(ishape[3])
    if h is None or w is None:
        raise ValueError(
            f"model has a dynamic input resolution {ishape}; re-export with a fixed square size"
        )
    if h != w:
        raise ValueError(f"RF-DETR needs a square input, got {h}x{w}")

    outputs = sess.get_outputs()
    if len(outputs) < 2:
        raise ValueError(f"expected >=2 outputs (boxes, logits), got {[o.name for o in outputs]}")

    # Prefer rfdetr's own output names; fall back to shape (boxes are the [B,Q,4]
    # one) so a hand-exported graph with different names still works.
    by_name = {o.name: o for o in outputs}
    boxes = by_name.get("dets")
    logits = by_name.get("labels")
    if boxes is None or logits is None:
        rank3 = [o for o in outputs if len(o.shape) == 3]
        boxes = next((o for o in rank3 if _dim(o.shape[2]) == 4), None)
        logits = next((o for o in rank3 if o is not boxes), None)
        if boxes is None or logits is None:
            raise ValueError(
                "could not identify the boxes/logits outputs; expected names 'dets' and "
                f"'labels', or two rank-3 outputs one of which ends in 4. Got: "
                f"{[(o.name, o.shape) for o in outputs]}"
            )

    return {
        "input": inputs[0].name,
        "resolution": h,
        "boxes": boxes.name,
        "logits": logits.name,
        # May be None when the graph declares them symbolic; the first inference
        # fills them in from the real array shapes.
        "num_queries": _dim(logits.shape[1]),
        "num_classes": _dim(logits.shape[2]),
    }


def class_names():
    """Class names from the sidecar, read once and cached.

    Cheap (a small text file), so unlike the graph shapes this does not wait for
    the model to load — ``/api/backends`` can report the names immediately.
    """
    global _class_names, _names_read
    if not _names_read:
        _class_names = _load_class_names()
        _names_read = True
    return _class_names


def _load_class_names():
    """Optional, purely cosmetic class names from a sidecar next to the model.

    Absent -> detections keep the ``class_{id}`` labels the YOLO path also uses.
    """
    meta = _MODEL_DIR / "metadata.json"
    if meta.exists():
        try:
            names = json.loads(meta.read_text(encoding="utf-8")).get("class_names")
            if names:
                return [str(n) for n in names]
        except (OSError, ValueError):
            pass
    txt = _MODEL_DIR / "classes.txt"
    if txt.exists():
        try:
            names = [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if names:
                return names
        except OSError:
            pass
    return None


def _ensure_loaded():
    global _session, _provider, _load_error, _spec
    if _session is not None or _load_error is not None:
        return
    with _load_lock:
        if _session is not None or _load_error is not None:
            return
        try:
            ok, reason = importable()
            if not ok:
                raise RuntimeError(reason)
            preload_cuda_libs()
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3                # silence per-run warnings
            if _USE_TRT:
                (_MODEL_DIR / "trt_cache").mkdir(parents=True, exist_ok=True)
            sess = ort.InferenceSession(str(_MODEL), so, providers=_providers())
            _spec = _describe(sess)
            _session = sess
            _provider = sess.get_providers()[0]
        except Exception as e:  # noqa: BLE001 - surface any load failure to the UI
            _load_error = f"{type(e).__name__}: {e}"


def status() -> dict:
    """Backend status for ``/api/backends`` — never raises, never loads the model."""
    ok, reason = importable()
    return {
        "available": ok and _load_error is None,
        "reason": _load_error or reason,
        "model_loaded": _session is not None,
        "backend": "onnx",
        "provider": _provider,
        "model": _MODEL.name,
        "model_dir": str(_MODEL_DIR),
        "resolution": _spec.get("resolution"),
        "num_queries": _spec.get("num_queries"),
        "num_classes": _spec.get("num_classes"),
        "class_names": class_names(),
        "num_select": NUM_SELECT,
    }


def label_for(class_id: int) -> str:
    """Class name from the optional sidecar, else the repo-wide ``class_{id}``."""
    names = class_names()
    if names and 0 <= class_id < len(names):
        return names[class_id]
    return f"class_{class_id}"


def preprocess(image_path: str, resolution: int) -> np.ndarray:
    """Image file -> [1, 3, R, R] float32, matching ``RFDETR.predict``.

    A plain square stretch (no letterbox, no aspect-ratio preservation), because
    that is what rfdetr's own predict() does — ``F.resize(img, [R, R])``.

    Two details are load-bearing for matching PyTorch, both measured against
    ``torchvision.transforms.functional.resize`` on this pipeline:

    * **PIL bilinear, not cv2.** torchvision's tensor resize is antialiased by
      default and PIL matches it closely; cv2's INTER_AREA drifts to 0.23 and
      INTER_LINEAR to 0.45 (0-1 scale), enough to move boxes by tens of pixels.
    * **Rescale before resizing, not after.** Resizing the uint8 image and
      dividing afterwards quantises the input to 1/255 and still costs a few
      pixels of box error. Resizing in float (PIL "F" mode, one pass per
      channel) is bit-exact with torchvision. It costs ~25 ms per image on top
      of the JPEG decode, which is a fair trade for provable parity.
    """
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    size = (resolution, resolution)
    rgb = np.stack([
        np.asarray(Image.fromarray(arr[:, :, c], mode="F").resize(size, Image.BILINEAR))
        for c in range(3)
    ], axis=-1)

    rgb = (rgb - MEANS) / STDS
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def postprocess(boxes: np.ndarray, logits: np.ndarray, conf_threshold: float) -> list[dict]:
    """Raw graph outputs -> the repo's normalised-centre annotation dicts.

    Port of ``rfdetr.models.postprocess.PostProcess``: sigmoid, then top-K over
    the flattened (query x class) cross-product, so a single query can produce
    one detection per surviving class.

    There is **no NMS** — RF-DETR is a DETR-family set predictor trained with
    Hungarian matching, so its queries are already de-duplicated. (The Triton
    YOLO path is also NMS-free, but for the different reason that its export
    bakes NMS into the graph.)
    """
    if boxes.ndim == 3:
        boxes = boxes[0]
    if logits.ndim == 3:
        logits = logits[0]

    num_classes = logits.shape[1]
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))    # sigmoid
    flat = probs.reshape(-1)

    k = min(NUM_SELECT, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    top = top[np.argsort(-flat[top])]                           # highest score first

    query_idx = top // num_classes
    class_idx = top % num_classes
    scores = flat[top]

    keep = scores >= conf_threshold
    query_idx, class_idx, scores = query_idx[keep], class_idx[keep], scores[keep]

    detections = []
    for q, c, score in zip(query_idx, class_idx, scores):
        cx, cy, bw, bh = boxes[q].astype(np.float32)

        # Clamp in corner space so a box running off the edge is cropped rather
        # than shifted, then convert back to centre form.
        x1 = min(max(float(cx - bw / 2), 0.0), 1.0)
        y1 = min(max(float(cy - bh / 2), 0.0), 1.0)
        x2 = min(max(float(cx + bw / 2), 0.0), 1.0)
        y2 = min(max(float(cy + bh / 2), 0.0), 1.0)
        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(c)
        detections.append({
            "class_id": class_id,
            "label": label_for(class_id),
            "x_center": float(round((x1 + x2) / 2, 6)),
            "y_center": float(round((y1 + y2) / 2, 6)),
            "width": float(round(x2 - x1, 6)),
            "height": float(round(y2 - y1, 6)),
            "confidence": float(round(float(score), 4)),
        })

    return detections


def _infer_sync(image_path: str, conf_threshold: float) -> list[dict]:
    global _spec
    _ensure_loaded()
    if _load_error is not None:
        raise RuntimeError(_load_error)

    tensor = preprocess(image_path, _spec["resolution"])
    boxes, logits = _session.run(
        [_spec["boxes"], _spec["logits"]], {_spec["input"]: tensor}
    )
    # Fill in dims the graph declared symbolically, so status() can report them.
    if _spec.get("num_queries") is None or _spec.get("num_classes") is None:
        _spec = {**_spec, "num_queries": int(logits.shape[-2]), "num_classes": int(logits.shape[-1])}
    return postprocess(boxes, logits, conf_threshold)


async def infer(image_path: str, conf_threshold: float) -> list[dict]:
    """Detect on one image. Serialised through a single worker thread.

    One worker means one GPU op at a time and none of it on the event loop, the
    same arrangement ``app/sam_onnx.py`` uses. A side effect is that the caller's
    ``batch_size`` only controls progress granularity for this backend, not real
    concurrency.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, _infer_sync, image_path, conf_threshold)
