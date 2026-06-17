"""SAM 3 in-process point-prompt backend (lazy-loaded).

Mirrors the official facebookresearch/sam3 interactive API:

    model = build_sam3_image_model(device, enable_inst_interactivity=True)
    processor = Sam3Processor(model)
    state = processor.set_image(pil_image)          # heavy ENCODER, once per image
    masks, scores, _ = model.predict_inst(          # light DECODER, per click
        state, point_coords=px_xy, point_labels=labels, multimask_output=...)

The ``state`` returned by ``set_image`` IS the cached image embedding; we keep
an LRU of these keyed by filename so each click reuses it. All GPU work runs in
a single-worker executor (serializes the GPU, keeps it off the async loop).

torch/sam3 are imported lazily so the rest of the app still boots in an
environment without them (SAM mode then simply reports unavailable).
"""

import asyncio
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
MULTIMASK_DEFAULT = False   # predict_inst multimask_output default
CACHE_SIZE = 3              # how many image embeddings to keep warm

# ── Lazy-loaded singletons ──────────────────────────────────────────────────
_model = None
_processor = None
_torch = None
_device = None
_load_error = None
_load_lock = threading.Lock()

_states = OrderedDict()              # filename -> inference_state (embedding)
_states_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam")


def importable() -> tuple[bool, str]:
    """Whether torch + sam3 can be imported in this interpreter (no model load)."""
    import importlib.util as u
    if u.find_spec("torch") is None:
        return False, "torch not installed in this interpreter"
    if u.find_spec("sam3") is None:
        return False, "sam3 package not installed in this interpreter"
    return True, "ok"


def _ensure_loaded():
    global _model, _processor, _torch, _device, _load_error
    if _model is not None or _load_error is not None:
        return
    with _load_lock:
        if _model is not None or _load_error is not None:
            return
        try:
            import torch
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            _torch = torch
            _device = "cuda" if torch.cuda.is_available() else "cpu"
            model = build_sam3_image_model(
                device=_device, enable_inst_interactivity=True
            )
            _processor = Sam3Processor(model)
            _model = model
        except Exception as e:  # noqa: BLE001 - report any load failure to the UI
            _load_error = f"{type(e).__name__}: {e}"


def _autocast():
    if _device == "cuda":
        return _torch.autocast("cuda", dtype=_torch.bfloat16)
    return nullcontext()


def status(filename: str | None = None) -> dict:
    ok, reason = importable()
    embedded = False
    if filename:
        with _states_lock:
            embedded = filename in _states
    return {
        "available": ok and _load_error is None,
        "reason": _load_error or reason,
        "model_loaded": _model is not None,
        "embedded": embedded,
        "multimask_default": MULTIMASK_DEFAULT,
        "backend": "pytorch",
        "provider": "cuda" if _device == "cuda" else _device,
    }


# ── GPU work (runs in the single-worker executor) ──────────────────────────────

def _embed_sync(filename: str, image_path: str):
    _ensure_loaded()
    if _model is None:
        raise RuntimeError(_load_error or "SAM unavailable")
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    with _autocast():
        state = _processor.set_image(img)
    with _states_lock:
        _states[filename] = state
        _states.move_to_end(filename)
        while len(_states) > CACHE_SIZE:
            _states.popitem(last=False)
    return (state["original_width"], state["original_height"])


def _get_state(filename: str, image_path: str):
    with _states_lock:
        state = _states.get(filename)
        if state is not None:
            _states.move_to_end(filename)
            return state
    _embed_sync(filename, image_path)
    with _states_lock:
        return _states.get(filename)


def _mask_to_norm_box(mask: np.ndarray, w: int, h: int):
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw = (x2 - x1 + 1)
    bh = (y2 - y1 + 1)
    return {
        "x_center": round((x1 + bw / 2) / w, 6),
        "y_center": round((y1 + bh / 2) / h, 6),
        "width": round(bw / w, 6),
        "height": round(bh / h, 6),
    }


def _predict_sync(filename, image_path, points_norm, labels, multimask):
    _ensure_loaded()
    if _model is None:
        raise RuntimeError(_load_error or "SAM unavailable")
    state = _get_state(filename, image_path)
    w = state["original_width"]
    h = state["original_height"]

    coords = np.array([[p[0] * w, p[1] * h] for p in points_norm], dtype=np.float32)
    lbls = np.array(labels, dtype=np.int32)

    with _autocast():
        masks, scores, _ = _model.predict_inst(
            state,
            point_coords=coords,
            point_labels=lbls,
            multimask_output=bool(multimask),
        )

    masks = np.asarray(masks)
    scores = np.asarray(scores).reshape(-1)
    if masks.ndim == 3:
        idx = int(np.argmax(scores)) if (multimask and scores.size > 1) else 0
        m = masks[idx].astype(bool)
        score = float(scores[idx]) if scores.size else 0.0
    else:
        m = masks.astype(bool)
        score = float(scores[0]) if scores.size else 0.0

    box = _mask_to_norm_box(m, w, h)
    return box, score


# ── Async wrappers used by the routes ──────────────────────────────────────────

async def embed(filename: str, image_path: str):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, _embed_sync, filename, image_path)


async def predict(filename, image_path, points_norm, labels, multimask):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _executor, _predict_sync, filename, image_path, points_norm, labels, multimask
    )


def clear_cache():
    with _states_lock:
        _states.clear()
