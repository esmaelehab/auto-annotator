"""Standalone verification of the SAM3-Tracker ONNX point-prompt pipeline.

Reproduces usls' `Sam3Tracker` exactly (see usls
src/models/vision/sam3_tracker/{impl,prompt,config}.rs):

  preprocess: RGB -> resize FitExact 1008x1008 (bilinear) -> /255 -> (v-0.5)/0.5 -> NCHW f32
  encoder:    pixel_values[1,3,1008,1008] -> image_embeddings.0/.1/.2
  decoder:    input_points[1,1,N,2] (model-space px, x*1008/W, y*1008/H),
              input_labels[1,1,N] int64 (1=pos,0=neg, -1=pad),
              input_boxes[1,0,4] (empty), + 3 embeddings
              -> iou_scores[1,1,3], pred_masks[1,1,3,h,w], object_score_logits[1,1,1]
  postprocess: pick best of 3 masks by IoU; sigmoid; threshold 0.5; bbox.

Usage:
  python scripts/verify_sam3_onnx.py [--provider cuda|trt|cpu] [--image demo.jpg]
"""

import argparse
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = "models/sam3"
ENCODER = f"{MODEL_DIR}/tracker-vision-encoder-fp16.onnx"
DECODER = f"{MODEL_DIR}/tracker-prompt-encoder-mask-decoder-fp16.onnx"
INPUT_SIZE = 1008


def providers(kind: str):
    if kind == "trt":
        return [
            ("TensorrtExecutionProvider", {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": f"{MODEL_DIR}/trt_cache",
                "trt_timing_cache_enable": True,
            }),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    if kind == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def preprocess(img: Image.Image) -> np.ndarray:
    im = img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0          # rescale 1/255
    arr = (arr - 0.5) / 0.5                                  # mean/std 0.5
    arr = np.transpose(arr, (2, 0, 1))[None]                # NCHW
    return np.ascontiguousarray(arr, dtype=np.float32)


def mask_to_norm_box(mask: np.ndarray):
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    h, w = mask.shape
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    return {
        "x_center": round((x1 + bw / 2) / w, 6),
        "y_center": round((y1 + bh / 2) / h, 6),
        "width": round(bw / w, 6),
        "height": round(bh / h, 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="cuda", choices=["cuda", "trt", "cpu"])
    ap.add_argument("--image", default=f"{MODEL_DIR}/demo.jpg")
    ap.add_argument("--point", default=None, help="norm x,y in [0,1]; default center")
    args = ap.parse_args()

    so = ort.SessionOptions()
    print(f"providers requested: {args.provider}")
    t = time.time()
    enc = ort.InferenceSession(ENCODER, so, providers=providers(args.provider))
    dec = ort.InferenceSession(DECODER, so, providers=providers(args.provider))
    print(f"sessions loaded in {time.time()-t:.2f}s")
    print(f"  encoder EP: {enc.get_providers()[0]}")
    print(f"  decoder EP: {dec.get_providers()[0]}")

    img = Image.open(args.image)
    W, H = img.size
    px = preprocess(img)

    # warm + timed encoder
    for i in range(2):
        t = time.time()
        emb = enc.run(None, {"pixel_values": px})
        dt = time.time() - t
        print(f"encoder run {i}: {dt*1000:.1f} ms  shapes={[e.shape for e in emb]}")

    if args.point:
        nx, ny = (float(v) for v in args.point.split(","))
    else:
        nx, ny = 0.5, 0.5
    # model-space pixel coords (norm * INPUT_SIZE, identical to usls norm*orig*scale)
    pts = np.array([[[[nx * INPUT_SIZE, ny * INPUT_SIZE]]]], dtype=np.float32)
    lbls = np.array([[[1]]], dtype=np.int64)
    boxes = np.zeros((1, 0, 4), dtype=np.float32)
    feed = {
        "input_points": pts,
        "input_labels": lbls,
        "input_boxes": boxes,
        "image_embeddings.0": emb[0],
        "image_embeddings.1": emb[1],
        "image_embeddings.2": emb[2],
    }
    for i in range(2):
        t = time.time()
        iou_scores, pred_masks, obj_logits = dec.run(None, feed)
        dt = time.time() - t
        print(f"decoder run {i}: {dt*1000:.1f} ms  "
              f"iou={iou_scores.shape} masks={pred_masks.shape} obj={obj_logits.shape}")

    iou = iou_scores[0, 0]                       # (3,)
    best = int(np.argmax(iou))
    logit = pred_masks[0, 0, best]               # (h, w)
    obj_score = 1.0 / (1.0 + np.exp(-obj_logits[0, 0, 0]))
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
    binmask = prob > 0.5
    box = mask_to_norm_box(binmask)
    print(f"\nimage {W}x{H}  point=({nx:.3f},{ny:.3f})")
    print(f"iou per mask: {iou}  best={best} iou={iou[best]:.3f} obj={obj_score:.3f}")
    print(f"mask res: {logit.shape}  positive px: {int(binmask.sum())}")
    print(f"NORMALIZED BOX: {box}")


if __name__ == "__main__":
    main()
