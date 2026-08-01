"""
Inference backends for auto-annotation.

Three backends: YOLO (fast) and VLM (flexible), both served by Triton, plus
RF-DETR, which runs locally in-process on onnxruntime and needs no server at
all (see ``app/rfdetr_onnx.py``).
"""

import asyncio
import base64
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
import tritonclient.grpc.aio as grpcclient
from tritonclient.utils import InferenceServerException
from PIL import Image

from app import rfdetr_onnx

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference")


# ── VLM Backend Config ──────────────────────────────────────────────────────

VLM_TRITON_URL = "localhost:8001"
VLM_MODEL_NAME = "vlm_FP8"
VLM_SYSTEM_PROMPT = "You are an image analysis model specialized in object detection."
VLM_SAMPLING_PARAMETERS = {"temperature": "0.0", "max_tokens": "1024"}


# ── YOLO Backend Config ─────────────────────────────────────────────────────

YOLO_TRITON_URL = "localhost:8001"
YOLO_MODEL_NAME = "detection_model"
YOLO_INPUT_SIZE = 640
YOLO_CONF_THRESHOLD = 0.25


# ── RF-DETR Backend Config ──────────────────────────────────────────────────
# Local ONNX Runtime — no URL, no server. Model path and execution provider are
# configured with the RFDETR_* environment variables read by app/rfdetr_onnx.py.

RFDETR_CONF_THRESHOLD = 0.5


# ══════════════════════════════════════════════════════════════════════════════
# VLM Backend
# ══════════════════════════════════════════════════════════════════════════════

def image_to_base64(image_path: str, max_size: tuple = (960, 540)) -> str:
    img = Image.open(image_path)
    if img.width > max_size[0] or img.height > max_size[1]:
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


async def vlm_infer_single(image_path: str, prompt: str, request_id: str) -> dict:
    client = grpcclient.InferenceServerClient(url=VLM_TRITON_URL, verbose=False)
    b64 = image_to_base64(image_path)

    full_prompt = (
        f"<|im_start|>system\n{VLM_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"
        f"{prompt}<|im_end|>\n<|im_start|>assistant\n"
    )

    inputs = []
    inputs.append(grpcclient.InferInput("text_input", [1], "BYTES"))
    inputs[-1].set_data_from_numpy(np.array([full_prompt.encode("utf-8")], dtype=np.object_))

    inputs.append(grpcclient.InferInput("image", [1], "BYTES"))
    inputs[-1].set_data_from_numpy(np.array([b64.encode("utf-8")], dtype=np.object_))

    inputs.append(grpcclient.InferInput("stream", [1], "BOOL"))
    inputs[-1].set_data_from_numpy(np.array([False], dtype=bool))

    inputs.append(grpcclient.InferInput("sampling_parameters", [1], "BYTES"))
    inputs[-1].set_data_from_numpy(
        np.array([json.dumps(VLM_SAMPLING_PARAMETERS).encode("utf-8")], dtype=np.object_)
    )

    inputs.append(grpcclient.InferInput("exclude_input_in_output", [1], "BOOL"))
    inputs[-1].set_data_from_numpy(np.array([True], dtype=bool))

    outputs = [grpcclient.InferRequestedOutput("text_output")]

    async def single_request_iterator():
        yield {
            "model_name": VLM_MODEL_NAME,
            "inputs": inputs,
            "outputs": outputs,
            "request_id": request_id,
        }

    result_text = ""
    try:
        response_iterator = client.stream_infer(
            inputs_iterator=single_request_iterator(),
            stream_timeout=120.0,
        )
        async for response in response_iterator:
            result, error = response
            if error:
                return {"image": image_path, "error": str(error), "raw": ""}
            output = result.as_numpy("text_output")
            if output is not None:
                for token in output:
                    text = token.decode("utf-8") if isinstance(token, bytes) else token
                    result_text += text
    except InferenceServerException as e:
        return {"image": image_path, "error": str(e), "raw": ""}

    return {"image": image_path, "raw": result_text}


def parse_vlm_output(raw: str) -> list[dict]:
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw
        raw = raw.strip()

    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        elif isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass

    match = re.search(r'\[.*\]', raw, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    objects = []
    for match in re.finditer(r'\{[^{}]+\}', raw):
        try:
            obj = json.loads(match.group())
            if "bbox_2d" in obj:
                objects.append(obj)
        except json.JSONDecodeError:
            continue
    return objects


def vlm_to_yolo(bbox_2d: list, label: str = "person") -> dict:
    """Convert VLM 0-1000 bbox to YOLO 0-1 center format."""
    x1 = bbox_2d[0] / 1000
    y1 = bbox_2d[1] / 1000
    x2 = bbox_2d[2] / 1000
    y2 = bbox_2d[3] / 1000

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    x_center = max(0, min(1, (x1 + x2) / 2))
    y_center = max(0, min(1, (y1 + y2) / 2))
    width = max(0, min(1, x2 - x1))
    height = max(0, min(1, y2 - y1))

    return {
        "class_id": 0,
        "label": label,
        "x_center": round(x_center, 6),
        "y_center": round(y_center, 6),
        "width": round(width, 6),
        "height": round(height, 6),
    }


# ══════════════════════════════════════════════════════════════════════════════
# YOLO Backend
# ══════════════════════════════════════════════════════════════════════════════

def yolo_preprocess(image_path: str, input_size: int = YOLO_INPUT_SIZE) -> tuple:
    """Preprocess image with letterbox padding for YOLO."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load: {image_path}")

    orig_h, orig_w = img.shape[:2]
    scale = min(input_size / orig_w, input_size / orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)

    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    # BGR -> RGB, HWC -> CHW, normalize
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    tensor = np.expand_dims(tensor, axis=0).astype(np.float16)

    return tensor, (orig_h, orig_w), (scale, pad_x, pad_y)


def yolo_postprocess(
    output: np.ndarray,
    orig_shape: tuple,
    letterbox_params: tuple,
    conf_threshold: float,
) -> list[dict]:
    """Convert YOLO output to YOLO annotation format (0-1 normalized)."""
    scale, pad_x, pad_y = letterbox_params
    orig_h, orig_w = orig_shape

    detections = []
    if output.ndim == 3:
        output = output[0]

    for det in output:
        if len(det) < 6:
            continue

        x1, y1, x2, y2, conf, class_id = det[:6]
        if conf < conf_threshold:
            continue

        # Convert from letterbox to original pixel coordinates
        x1_px = (x1 - pad_x) / scale
        y1_px = (y1 - pad_y) / scale
        x2_px = (x2 - pad_x) / scale
        y2_px = (y2 - pad_y) / scale

        # Clamp to image bounds
        x1_px = max(0, min(x1_px, orig_w))
        y1_px = max(0, min(y1_px, orig_h))
        x2_px = max(0, min(x2_px, orig_w))
        y2_px = max(0, min(y2_px, orig_h))

        if x2_px <= x1_px or y2_px <= y1_px:
            continue

        # Convert to YOLO format (0-1 normalized, center format)
        x_center = ((x1_px + x2_px) / 2) / orig_w
        y_center = ((y1_px + y2_px) / 2) / orig_h
        width = (x2_px - x1_px) / orig_w
        height = (y2_px - y1_px) / orig_h

        detections.append({
            "class_id": int(class_id),
            "label": f"class_{int(class_id)}",
            "x_center": float(round(x_center, 6)),
            "y_center": float(round(y_center, 6)),
            "width": float(round(width, 6)),
            "height": float(round(height, 6)),
            "confidence": float(round(conf, 4)),
        })

    return detections


async def yolo_infer_single(
    image_path: str,
    conf_threshold: float = YOLO_CONF_THRESHOLD,
) -> dict:
    """Run YOLO inference on a single image."""
    try:
        client = grpcclient.InferenceServerClient(url=YOLO_TRITON_URL, verbose=False)
        tensor, orig_shape, letterbox_params = yolo_preprocess(image_path)

        inputs = [grpcclient.InferInput("images", tensor.shape, "FP16")]
        inputs[0].set_data_from_numpy(tensor)
        outputs = [grpcclient.InferRequestedOutput("output0")]

        result = await client.infer(
            model_name=YOLO_MODEL_NAME,
            inputs=inputs,
            outputs=outputs,
        )

        output = result.as_numpy("output0").astype(np.float32)
        detections = yolo_postprocess(output, orig_shape, letterbox_params, conf_threshold)

        return {"image": image_path, "detections": detections, "error": None}

    except Exception as e:
        return {"image": image_path, "detections": [], "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# RF-DETR Backend (local ONNX Runtime)
# ══════════════════════════════════════════════════════════════════════════════

async def rfdetr_infer_single(
    image_path: str,
    conf_threshold: float = RFDETR_CONF_THRESHOLD,
) -> dict:
    """Run RF-DETR inference on a single image."""
    try:
        detections = await rfdetr_onnx.infer(image_path, conf_threshold)
        return {"image": image_path, "detections": detections, "error": None}
    except Exception as e:
        return {"image": image_path, "detections": [], "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# Main Inference Entry Points
# ══════════════════════════════════════════════════════════════════════════════

async def run_inference(
    image_paths: list[str],
    prompt: str,
    batch_size: int = 8,
    progress_callback=None,
    backend: str = "vlm",
    conf_threshold: float = YOLO_CONF_THRESHOLD,
) -> dict:
    """
    Run inference on a list of images.

    Args:
        image_paths: List of image file paths
        prompt: Detection prompt (used for VLM backend)
        batch_size: Batch size for concurrent requests
        progress_callback: Callback function(done, total)
        backend: "vlm", "yolo" or "rfdetr"
        conf_threshold: Confidence threshold (detection backends only)

    Returns:
        {filename: [yolo_annotations]}
    """
    if backend == "yolo":
        return await run_yolo_inference(image_paths, batch_size, progress_callback, conf_threshold)
    elif backend == "rfdetr":
        return await run_rfdetr_inference(image_paths, batch_size, progress_callback, conf_threshold)
    else:
        return await run_vlm_inference(image_paths, prompt, batch_size, progress_callback)


async def run_vlm_inference(
    image_paths: list[str],
    prompt: str,
    batch_size: int = 8,
    progress_callback=None,
) -> dict:
    """Run VLM inference on images."""
    results = {}
    total = len(image_paths)

    logger.info(f"[VLM] Starting inference on {total} images, batch_size={batch_size}")

    for i in range(0, total, batch_size):
        batch = image_paths[i:i + batch_size]
        logger.info(f"[VLM] Batch {i//batch_size + 1}: processing images {i+1}-{min(i+batch_size, total)}")

        tasks = [
            vlm_infer_single(path, prompt, str(i + j))
            for j, path in enumerate(batch)
        ]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for res in batch_results:
            if isinstance(res, Exception):
                logger.error(f"[VLM] Request exception: {res}")
                continue

            filename = Path(res["image"]).name
            if "error" in res and res["error"]:
                logger.warning(f"[VLM] {filename}: error - {res['error']}")
                results[filename] = []
                continue

            raw = res.get("raw", "")
            detections = parse_vlm_output(raw)
            yolo_annotations = []
            for det in detections:
                if "bbox_2d" in det:
                    yolo_ann = vlm_to_yolo(det["bbox_2d"], det.get("label", "person"))
                    yolo_annotations.append(yolo_ann)
            results[filename] = yolo_annotations
            logger.info(f"[VLM] {filename}: {len(yolo_annotations)} detections")

        if progress_callback:
            progress_callback(min(i + batch_size, total), total)

    return results


async def run_yolo_inference(
    image_paths: list[str],
    batch_size: int = 8,
    progress_callback=None,
    conf_threshold: float = YOLO_CONF_THRESHOLD,
) -> dict:
    """Run YOLO inference on images."""
    results = {}
    total = len(image_paths)

    logger.info(f"[YOLO] Starting inference on {total} images, batch_size={batch_size}, conf={conf_threshold}")

    for i in range(0, total, batch_size):
        batch = image_paths[i:i + batch_size]
        logger.info(f"[YOLO] Batch {i//batch_size + 1}: processing images {i+1}-{min(i+batch_size, total)}")

        tasks = [yolo_infer_single(path, conf_threshold) for path in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for res in batch_results:
            if isinstance(res, Exception):
                logger.error(f"[YOLO] Request exception: {res}")
                continue

            filename = Path(res["image"]).name
            if res.get("error"):
                logger.warning(f"[YOLO] {filename}: error - {res['error']}")
                results[filename] = []
                continue

            detections = res.get("detections", [])
            results[filename] = detections
            logger.info(f"[YOLO] {filename}: {len(detections)} detections")

        if progress_callback:
            progress_callback(min(i + batch_size, total), total)

    return results


async def run_rfdetr_inference(
    image_paths: list[str],
    batch_size: int = 8,
    progress_callback=None,
    conf_threshold: float = RFDETR_CONF_THRESHOLD,
) -> dict:
    """Run RF-DETR inference on images.

    ``batch_size`` only controls how often progress is reported: the ONNX
    session is serialised behind a single worker thread, so the gathered tasks
    execute one after another rather than concurrently.
    """
    results = {}
    total = len(image_paths)

    logger.info(f"[RFDETR] Starting inference on {total} images, batch_size={batch_size}, conf={conf_threshold}")

    for i in range(0, total, batch_size):
        batch = image_paths[i:i + batch_size]
        logger.info(f"[RFDETR] Batch {i//batch_size + 1}: processing images {i+1}-{min(i+batch_size, total)}")

        tasks = [rfdetr_infer_single(path, conf_threshold) for path in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for res in batch_results:
            if isinstance(res, Exception):
                logger.error(f"[RFDETR] Request exception: {res}")
                continue

            filename = Path(res["image"]).name
            if res.get("error"):
                logger.warning(f"[RFDETR] {filename}: error - {res['error']}")
                results[filename] = []
                continue

            detections = res.get("detections", [])
            results[filename] = detections
            logger.info(f"[RFDETR] {filename}: {len(detections)} detections")

        if progress_callback:
            progress_callback(min(i + batch_size, total), total)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Backend Status Checks
# ══════════════════════════════════════════════════════════════════════════════

async def check_vlm_backend() -> dict:
    """Check if VLM backend is available."""
    try:
        client = grpcclient.InferenceServerClient(url=VLM_TRITON_URL, verbose=False)
        server_live = await client.is_server_live()
        model_ready = await client.is_model_ready(VLM_MODEL_NAME) if server_live else False
        await client.close()
        return {
            "available": server_live and model_ready,
            "server_live": server_live,
            "model_ready": model_ready,
            "url": VLM_TRITON_URL,
            "model": VLM_MODEL_NAME,
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e),
            "url": VLM_TRITON_URL,
            "model": VLM_MODEL_NAME,
        }


async def check_yolo_backend() -> dict:
    """Check if YOLO backend is available."""
    try:
        client = grpcclient.InferenceServerClient(url=YOLO_TRITON_URL, verbose=False)
        server_live = await client.is_server_live()
        model_ready = await client.is_model_ready(YOLO_MODEL_NAME) if server_live else False
        await client.close()
        return {
            "available": server_live and model_ready,
            "server_live": server_live,
            "model_ready": model_ready,
            "url": YOLO_TRITON_URL,
            "model": YOLO_MODEL_NAME,
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e),
            "url": YOLO_TRITON_URL,
            "model": YOLO_MODEL_NAME,
        }


async def check_rfdetr_backend() -> dict:
    """Check if the local RF-DETR ONNX backend is available.

    Purely local — reports whether onnxruntime and the model file are present,
    without loading the model. ``url``/``model_ready`` are included so the shape
    matches the Triton-backed checks the frontend already consumes.
    """
    try:
        st = await asyncio.to_thread(rfdetr_onnx.status)
        return {
            **st,
            "server_live": True,          # in-process; nothing to connect to
            "model_ready": st["available"],
            "url": None,
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e),
            "url": None,
            "model": "rfdetr",
        }


async def check_backends() -> dict:
    """Check status of all backends."""
    vlm_status, yolo_status, rfdetr_status = await asyncio.gather(
        check_vlm_backend(),
        check_yolo_backend(),
        check_rfdetr_backend(),
    )
    return {"vlm": vlm_status, "yolo": yolo_status, "rfdetr": rfdetr_status}
