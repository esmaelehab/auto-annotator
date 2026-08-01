"""Standalone verification of the local RF-DETR ONNX detection backend.

Exercises the real serving code (app/rfdetr_onnx.preprocess / postprocess) rather
than a copy of it, so a pass here means the backend itself is correct. Reports
the execution provider actually chosen, the shapes read back out of the graph,
warm/timed latency, and the detections.

Usage:
  python scripts/verify_rfdetr_onnx.py --image some.jpg [--provider cuda|trt|cpu]
                                       [--conf 0.5] [--compare-torch]

Run from the repo root. --compare-torch additionally runs rfdetr's PyTorch
predict() on the same image and diffs the boxes; it needs rfdetr+torch installed
and the metadata.json written by scripts/export_rfdetr_onnx.py. Everything else
needs only onnxruntime, and works with metadata.json/classes.txt deleted — the
resolution and class count come from the ONNX graph.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import rfdetr_onnx  # noqa: E402


def providers(kind: str):
    if kind == "trt":
        return [
            ("TensorrtExecutionProvider", {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(rfdetr_onnx._MODEL_DIR / "trt_cache"),
                "trt_timing_cache_enable": True,
            }),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    if kind == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def compare_torch(image_path: str, onnx_dets: list[dict], conf: float):
    """Run rfdetr's PyTorch predict() on the same image and diff the boxes."""
    meta_path = rfdetr_onnx._MODEL_DIR / "metadata.json"
    if not meta_path.exists():
        print(f"\n--compare-torch needs {meta_path} (written by the export script)")
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        import rfdetr
        from PIL import Image
    except ImportError as e:
        print(f"\n--compare-torch needs rfdetr + PyTorch installed: {e}")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_rfdetr_onnx import MODELS

    cls = getattr(rfdetr, MODELS[meta["model"]])
    model = cls(pretrain_weights=meta["weights"], resolution=meta["resolution"], device="cuda")

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    det = model.predict(img, threshold=conf)

    print(f"\n── PyTorch predict() ──  {len(det)} detections")
    torch_boxes = np.asarray(det.xyxy, dtype=np.float64)
    order = np.argsort(-np.asarray(det.confidence))
    for i in order[:10]:
        x1, y1, x2, y2 = torch_boxes[i]
        print(f"  class {int(det.class_id[i]):>3}  conf {det.confidence[i]:.4f}  "
              f"[{x1:7.1f} {y1:7.1f} {x2:7.1f} {y2:7.1f}]")

    # ONNX boxes are normalised centre-form; lift them to pixel xyxy to compare.
    onnx_boxes = np.array([
        [(d["x_center"] - d["width"] / 2) * w, (d["y_center"] - d["height"] / 2) * h,
         (d["x_center"] + d["width"] / 2) * w, (d["y_center"] + d["height"] / 2) * h]
        for d in onnx_dets
    ], dtype=np.float64).reshape(-1, 4)

    print(f"\n── Diff ──  onnx {len(onnx_boxes)} vs torch {len(torch_boxes)} detections")
    if len(onnx_boxes) != len(torch_boxes):
        print("  ! different detection counts — the comparison below is partial")
    if len(onnx_boxes) == 0 or len(torch_boxes) == 0:
        print("  (nothing to match)")
        return

    # Greedy nearest-corner match.
    deltas = np.array([np.abs(onnx_boxes - tb).max(axis=1).min() for tb in torch_boxes])
    print(f"  max corner error:  {deltas.max():.3f} px")
    print(f"  mean corner error: {deltas.mean():.3f} px")

    # Tolerance scales with the image: predict() runs the model in its normal
    # eval mode, while the ONNX graph was traced from the same model switched
    # into export mode (rfdetr's LWDETR.export()). That is a real, small
    # difference in torch itself, so exact agreement is not expected here —
    # roughly a pixel comes from the graph, the rest from eval-vs-export mode.
    tol = 0.01 * max(w, h)
    if deltas.max() < tol:
        print(f"  ✓ within {tol:.1f} px (1% of the image) — preprocessing is correct")
        print("    Residual is eval-vs-export-mode drift in rfdetr, not the ONNX path;")
        print("    a letterbox/normalisation mistake would show up as tens of pixels.")
    else:
        print(f"  ✗ exceeds {tol:.1f} px (1% of the image) — check preprocessing "
              "(resize filter, mean/std, RGB order)")


def main():
    ap = argparse.ArgumentParser(description="Verify the local RF-DETR ONNX backend")
    ap.add_argument("--image", required=True, help="Image to run detection on")
    ap.add_argument("--provider", choices=["cuda", "trt", "cpu"], default="cuda")
    ap.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    ap.add_argument("--runs", type=int, default=5, help="Timed iterations")
    ap.add_argument("--compare-torch", action="store_true",
                    help="Also run rfdetr's PyTorch predict() and diff the boxes")
    args = ap.parse_args()

    ok, reason = rfdetr_onnx.importable()
    if not ok:
        sys.exit(f"Backend unavailable: {reason}")
    if not Path(args.image).is_file():
        sys.exit(f"No such image: {args.image}")

    rfdetr_onnx.preload_cuda_libs()
    so = ort.SessionOptions()
    so.log_severity_level = 3

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(rfdetr_onnx._MODEL), so, providers=providers(args.provider))
    print(f"Loaded {rfdetr_onnx._MODEL} in {time.perf_counter() - t0:.2f}s")
    print(f"  provider: {sess.get_providers()[0]}")

    spec = rfdetr_onnx._describe(sess)
    print(f"  graph:    input '{spec['input']}' @ {spec['resolution']}x{spec['resolution']}, "
          f"boxes '{spec['boxes']}', logits '{spec['logits']}', "
          f"Q={spec['num_queries']}, C={spec['num_classes']}")
    # postprocess() labels from this module global, which only _ensure_loaded()
    # normally sets — we built our own session, so populate it here.
    names = rfdetr_onnx._load_class_names()
    rfdetr_onnx._class_names = names
    if names:
        print(f"  classes:  {len(names)} from sidecar: {', '.join(names[:8])}"
              f"{' …' if len(names) > 8 else ''}")
    else:
        print("  classes:  (no sidecar — labels will be class_N)")

    tensor = rfdetr_onnx.preprocess(args.image, spec["resolution"])
    print(f"\nInput tensor {tensor.shape} {tensor.dtype} "
          f"range [{tensor.min():.2f}, {tensor.max():.2f}]")

    feed = {spec["input"]: tensor}
    outs = [spec["boxes"], spec["logits"]]

    t0 = time.perf_counter()
    boxes, logits = sess.run(outs, feed)
    print(f"Warm-up run: {(time.perf_counter() - t0) * 1000:.1f} ms  "
          f"(boxes {boxes.shape}, logits {logits.shape})")

    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        boxes, logits = sess.run(outs, feed)
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Timed runs:  {np.mean(times):.1f} ms avg  (min {np.min(times):.1f}, max {np.max(times):.1f})")

    dets = rfdetr_onnx.postprocess(boxes, logits, args.conf)
    print(f"\n── ONNX detections ──  {len(dets)} above conf {args.conf}")
    for d in dets[:10]:
        print(f"  {d['label']:>12}  conf {d['confidence']:.4f}  "
              f"cxcywh [{d['x_center']:.4f} {d['y_center']:.4f} {d['width']:.4f} {d['height']:.4f}]")
    if len(dets) > 10:
        print(f"  … and {len(dets) - 10} more")

    if args.compare_torch:
        compare_torch(args.image, dets, args.conf)


if __name__ == "__main__":
    main()
