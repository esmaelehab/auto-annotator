"""SAM 3 ONNX / TensorRT point-prompt backend (lazy-loaded).

A faithful Python port of usls' ``Sam3Tracker`` (jamjamjon/usls,
``src/models/vision/sam3_tracker/{config,impl,prompt}.rs``). It runs the two
ONNX models published with the usls release (``jamjamjon/assets`` tag ``sam3``)
through onnxruntime-gpu:

    tracker-vision-encoder-fp16.onnx                 heavy image encoder
        pixel_values[1,3,1008,1008] f32
          -> image_embeddings.0 [1,32,288,288]
             image_embeddings.1 [1,64,144,144]
             image_embeddings.2 [1,256,72,72]

    tracker-prompt-encoder-mask-decoder-fp16.onnx    light per-click decoder
        input_points[1,1,N,2] f32  (model-space px = norm * 1008)
        input_labels[1,1,N]   i64  (1=fg, 0=bg, -1=pad)
        input_boxes [1,0,4]   f32  (empty for point-only)
        image_embeddings.0/1/2 f32 (from encoder)
          -> iou_scores[1,1,3], pred_masks[1,1,3,288,288], object_score_logits[1,1,1]

Preprocess (usls Config::sam3 + processor_config.json): RGB, resize FitExact to
1008x1008 (bilinear), rescale 1/255, normalise (v-0.5)/0.5, NCHW float32.
Postprocess: pick the highest-IoU of the 3 masks, sigmoid, threshold 0.5, bbox.

Execution providers, in order: TensorRT (opt-in, ``SAM_TRT=1``) -> CUDA -> CPU.
The CUDA/TRT providers need cuDNN/cuBLAS on the loader path; we preload the
``nvidia-*`` wheels' shared libs via ctypes (RTLD_GLOBAL) so the server works
regardless of how it was launched.

The public interface mirrors ``app/sam.py`` exactly (``importable``, ``status``,
``embed``, ``predict``, ``clear_cache``, ``MULTIMASK_DEFAULT``) so it is a drop-in
backend behind ``app/sam.py``'s dispatcher.
"""

import asyncio
import ctypes
import importlib.util
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_SIZE = 1008
MULTIMASK_DEFAULT = False          # API-compat; we always keep the best-IoU mask
CACHE_SIZE = 3                     # how many image embeddings to keep warm

_MODEL_DIR = Path(os.environ.get(
    "SAM_MODEL_DIR",
    str(Path(__file__).resolve().parent.parent / "models" / "sam3"),
))
_ENCODER = _MODEL_DIR / os.environ.get("SAM_ENCODER_FILE", "tracker-vision-encoder-fp16.onnx")
_DECODER = _MODEL_DIR / os.environ.get("SAM_DECODER_FILE", "tracker-prompt-encoder-mask-decoder-fp16.onnx")
_USE_TRT = os.environ.get("SAM_TRT", "0") == "1"

# ── Lazy-loaded singletons ──────────────────────────────────────────────────
_encoder = None
_decoder = None
_provider = None                   # name of the EP actually in use
_load_error = None
_load_lock = threading.Lock()
_libs_preloaded = False
_dll_dir_handles = []              # keep os.add_dll_directory cookies alive (Windows)

_states = OrderedDict()            # filename -> {"emb": [e0,e1,e2], "w": W, "h": H}
_states_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam-onnx")


def importable() -> tuple[bool, str]:
    """Whether onnxruntime + the ONNX model files are available (no model load)."""
    if importlib.util.find_spec("onnxruntime") is None:
        return False, "onnxruntime not installed in this interpreter"
    if not _ENCODER.exists():
        return False, f"encoder model missing: {_ENCODER}"
    if not _DECODER.exists():
        return False, f"decoder model missing: {_DECODER}"
    return True, "ok"


def _nvidia_lib_dirs():
    """Dirs holding the CUDA/cuDNN shared libs from the nvidia-* (and torch)
    wheels, for the current OS — ``<pkg>/lib`` on Linux, ``<pkg>/bin`` on Windows."""
    subdir = "bin" if os.name == "nt" else "lib"
    dirs = []
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        root = Path(list(spec.submodule_search_locations)[0])
        dirs += sorted(p for p in root.glob(f"*/{subdir}") if p.is_dir())
    spec_t = importlib.util.find_spec("torch")
    if spec_t and spec_t.submodule_search_locations:
        tlib = Path(list(spec_t.submodule_search_locations)[0]) / "lib"
        if tlib.is_dir():
            dirs.append(tlib)
    return dirs


def _preload_cuda_libs():
    """Make the CUDA/cuDNN libs from the nvidia-* (and torch) wheels reachable so
    onnxruntime's CUDA/TensorRT providers load without a manual PATH/LD_LIBRARY_PATH.

    Linux: dlopen each ``.so`` with RTLD_GLOBAL. Windows: prepend each DLL dir to
    PATH *and* register it via ``os.add_dll_directory`` — onnxruntime resolves its
    CUDA provider DLL's transitive deps (cublasLt, cudnn, …) through the process
    PATH, which Windows reads dynamically; ``add_dll_directory`` alone is not
    always honoured for those. Best-effort — failures fall through to the loader."""
    global _libs_preloaded
    if _libs_preloaded:
        return
    _libs_preloaded = True
    dirs = _nvidia_lib_dirs()
    if os.name == "nt":
        extra = os.pathsep.join(str(d) for d in dirs)
        if extra:
            os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")
        for d in dirs:
            try:
                _dll_dir_handles.append(os.add_dll_directory(str(d)))
            except OSError:
                pass
    else:
        for d in dirs:
            for so in sorted(d.glob("*.so*")):
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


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


def _ensure_loaded():
    global _encoder, _decoder, _provider, _load_error
    if _encoder is not None or _load_error is not None:
        return
    with _load_lock:
        if _encoder is not None or _load_error is not None:
            return
        try:
            _preload_cuda_libs()
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3                # silence per-run warnings
            provs = _providers()
            if _USE_TRT and (_MODEL_DIR / "trt_cache").parent.exists():
                (_MODEL_DIR / "trt_cache").mkdir(exist_ok=True)
            enc = ort.InferenceSession(str(_ENCODER), so, providers=provs)
            dec = ort.InferenceSession(str(_DECODER), so, providers=provs)
            _encoder, _decoder = enc, dec
            _provider = enc.get_providers()[0]
        except Exception as e:  # noqa: BLE001 - surface any load failure to the UI
            _load_error = f"{type(e).__name__}: {e}"


def status(filename: str | None = None) -> dict:
    ok, reason = importable()
    embedded = False
    if filename:
        with _states_lock:
            embedded = filename in _states
    return {
        "available": ok and _load_error is None,
        "reason": _load_error or reason,
        "model_loaded": _encoder is not None,
        "embedded": embedded,
        "multimask_default": MULTIMASK_DEFAULT,
        "backend": "onnx",
        "provider": _provider,
    }


# ── Preprocess / postprocess (match usls Sam3Tracker exactly) ───────────────

def _preprocess(image_path: str) -> np.ndarray:
    from PIL import Image
    im = Image.open(image_path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))[None]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _mask_to_norm_box(mask: np.ndarray, w: int | None = None, h: int | None = None):
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    if w is None or h is None:
        h, w = mask.shape
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    return {
        "x_center": round((x1 + bw / 2) / w, 6),
        "y_center": round((y1 + bh / 2) / h, 6),
        "width": round(bw / w, 6),
        "height": round(bh / h, 6),
    }


# ── GPU work (runs in the single-worker executor) ───────────────────────────

def _embed_sync(filename: str, image_path: str):
    _ensure_loaded()
    if _encoder is None:
        raise RuntimeError(_load_error or "SAM unavailable")
    from PIL import Image
    w, h = Image.open(image_path).size
    px = _preprocess(image_path)
    emb = _encoder.run(None, {"pixel_values": px})
    with _states_lock:
        _states[filename] = {"emb": emb, "w": w, "h": h}
        _states.move_to_end(filename)
        while len(_states) > CACHE_SIZE:
            _states.popitem(last=False)
    return (w, h)


def _get_state(filename: str, image_path: str):
    with _states_lock:
        st = _states.get(filename)
        if st is not None:
            _states.move_to_end(filename)
            return st
    _embed_sync(filename, image_path)
    with _states_lock:
        return _states.get(filename)


def _predict_sync(filename, image_path, points_norm, labels, multimask):
    _ensure_loaded()
    if _decoder is None:
        raise RuntimeError(_load_error or "SAM unavailable")
    st = _get_state(filename, image_path)
    emb = st["emb"]

    n = len(points_norm)
    pts = np.array(points_norm, dtype=np.float32).reshape(n, 2) * INPUT_SIZE
    input_points = pts.reshape(1, 1, n, 2).astype(np.float32)
    input_labels = np.array(labels, dtype=np.int64).reshape(1, 1, n)
    input_boxes = np.zeros((1, 0, 4), dtype=np.float32)

    iou_scores, pred_masks, obj_logits = _decoder.run(None, {
        "input_points": input_points,
        "input_labels": input_labels,
        "input_boxes": input_boxes,
        "image_embeddings.0": emb[0],
        "image_embeddings.1": emb[1],
        "image_embeddings.2": emb[2],
    })

    iou = iou_scores[0, 0]                              # (3,)
    best = int(np.argmax(iou))
    logit = pred_masks[0, 0, best]                      # (h, w)
    obj_score = float(1.0 / (1.0 + np.exp(-obj_logits[0, 0, 0])))
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
    box = _mask_to_norm_box(prob > 0.5)
    score = float(iou[best]) * obj_score               # usls confidence = iou * obj_score
    return box, score


# ── Async wrappers used by the routes ───────────────────────────────────────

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
