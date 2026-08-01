"""Export an RF-DETR checkpoint (.pth) to ONNX for the local detection backend.

OFFLINE, OPTIONAL TOOL — the server does not need this and does not import it.
It requires `rfdetr` (which pulls in PyTorch) and a CUDA GPU, so run it once
from an environment that already has them, e.g.:

  ~/miniconda3/envs/sam3_env/bin/python scripts/export_rfdetr_onnx.py \
      --model rfdetr-medium --weights ~/rtdetr_finetuning/rf-detr-medium.pth --size 560

  pip install -r requirements-rfdetr-export.txt   # if starting from a bare env

Output lands in models/rfdetr/ (gitignored) as model.onnx + classes.txt +
metadata.json. Only model.onnx is required at serve time — app/rfdetr_onnx.py
reads the input resolution and class count out of the graph itself. classes.txt
and metadata.json only supply human-readable class *names*.

This is a thin wrapper around rfdetr's own exporter (RFDETR.export ->
rfdetr/export/_onnx/exporter.py), which emits a plain ORT-runnable graph:

    input  [1, 3, R, R] f32
      -> dets   [1, Q, 4]   pred_boxes, cxcywh, normalised 0-1
         labels [1, Q, C]   pred_logits, raw

Note it is deliberately NOT based on the DeepStream exporter
(rtdetr_finetuning/export_rfdetr.py): that one rewrites deformable attention
into a `TRT::MultiscaleDeformableAttnPlugin_TRT` node, which is a TensorRT
plugin op that ONNX Runtime cannot execute, and folds a top-K + pixel-scaling
head into the graph for the DeepStream parser. We want neither here.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "models" / "rfdetr"

MODELS = {
    "rfdetr-nano": "RFDETRNano",
    "rfdetr-small": "RFDETRSmall",
    "rfdetr-medium": "RFDETRMedium",
    "rfdetr-base": "RFDETRBase",
    "rfdetr-large": "RFDETRLarge",
}


def build_model(model_name: str, weights: str, size: int | None):
    """Instantiate the requested RF-DETR variant with the given checkpoint.

    ``size=None`` keeps the variant's native resolution (e.g. 576 for medium),
    which is always valid — see check_size().
    """
    try:
        import rfdetr
    except ImportError:
        sys.exit(
            "rfdetr is not installed in this interpreter.\n"
            "This is an offline export tool — install it (and PyTorch) with:\n"
            "    pip install -r requirements-rfdetr-export.txt\n"
            "or run this script with an interpreter that already has rfdetr."
        )

    cls = getattr(rfdetr, MODELS[model_name])
    kwargs = {"pretrain_weights": weights, "device": "cuda"}
    if size is not None:
        kwargs["resolution"] = size
    return cls(**kwargs)


def native_resolution(model) -> int:
    """The variant's default resolution, ignoring any --size we passed in."""
    fields = getattr(type(model.model_config), "model_fields", {})
    field = fields.get("resolution")
    return getattr(field, "default", None) or model.model_config.resolution


def check_size(model, size: int):
    """Fail early, with the valid sizes spelled out.

    The windowed backbone needs the resolution divisible by
    ``patch_size * num_windows``; rfdetr's exporter raises on this too, but only
    after the checkpoint has loaded, and without suggesting an alternative.
    """
    cfg = model.model_config
    patch, windows = getattr(cfg, "patch_size", 16), getattr(cfg, "num_windows", 1)
    block = patch * windows
    if size % block == 0:
        return
    lower, upper = (size // block) * block, ((size // block) + 1) * block
    sys.exit(
        f"--size {size} is not divisible by {block} "
        f"(patch_size={patch} * num_windows={windows}).\n"
        f"Nearest valid sizes: {lower} or {upper}. "
        f"This variant's native resolution is {native_resolution(model)} — omit --size to use it."
    )


def resolve_class_names(class_names: list[str], nc: int) -> tuple[list[str], str]:
    """Build an index-aligned name list for the graph's ``nc`` logit channels.

    The classifier is ``nn.Linear(hidden_dim, num_classes)``, and RF-DETR trains
    on COCO-format data where a detection's channel index *is* its
    ``category_id``. Those ids conventionally start at 1, so a positional list of
    names is off by one — and for the stock COCO checkpoint it is worse than that,
    since ``RFDETR.class_names`` returns 80 names for a 91-channel head whose ids
    run 1..90 with gaps.

    Returns ``(names, how)`` where ``how`` explains the mapping that was used, so
    the export can print it and the user can sanity-check it.
    """
    from rfdetr.assets.coco_classes import COCO_CLASSES, COCO_CLASS_NAMES

    if list(class_names) == list(COCO_CLASS_NAMES):
        # Stock COCO head: names are keyed by category id, with gaps.
        return ([COCO_CLASSES.get(i, f"class_{i}") for i in range(nc)],
                "COCO category ids (index 0 and the id gaps are unused)")

    if len(class_names) == nc:
        return (list(class_names), "checkpoint class_names, index-aligned")

    if len(class_names) == nc - 1:
        # Custom head trained on category ids 1..N — channel 0 goes unused.
        return (["background"] + list(class_names),
                "checkpoint class_names shifted by 1 (category ids start at 1)")

    return ([class_names[i] if i < len(class_names) else f"class_{i}" for i in range(nc)],
            f"padded: checkpoint has {len(class_names)} names for {nc} channels — VERIFY classes.txt")


def graph_info(onnx_path: Path) -> dict:
    """Read back input resolution and class count from the exported graph.

    Authoritative — this is exactly what the runtime will see, so class names
    get padded/truncated to match it rather than to the config's num_classes.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    graph = model.graph

    def dims(value_info):
        return [d.dim_value if d.HasField("dim_value") else None
                for d in value_info.type.tensor_type.shape.dim]

    resolution = dims(graph.input[0])[2]
    outputs = {o.name: dims(o) for o in graph.output}
    logits = outputs.get("labels")
    if logits is None:                                  # fall back on shape
        logits = next((d for d in outputs.values() if len(d) == 3 and d[2] != 4), None)
    num_classes = logits[2] if logits else None
    num_queries = logits[1] if logits else None

    return {"resolution": resolution, "num_classes": num_classes, "num_queries": num_queries}


def main():
    ap = argparse.ArgumentParser(description="Export RF-DETR to ONNX for the local backend")
    ap.add_argument("-m", "--model", required=True, choices=sorted(MODELS),
                    help="RF-DETR variant matching the checkpoint")
    ap.add_argument("-w", "--weights", required=True, help="Input .pth checkpoint")
    ap.add_argument("-s", "--size", type=int, default=None,
                    help="Square inference resolution; default is the variant's "
                         "native one (e.g. 576 for medium). Must be divisible by "
                         "patch_size * num_windows.")
    ap.add_argument("-o", "--out", type=Path, default=DEST,
                    help=f"Output directory (default {DEST})")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Dump the full ONNX graph during export")
    args = ap.parse_args()

    if not Path(args.weights).is_file():
        sys.exit(f"Invalid weights file: {args.weights}")

    print(f"Opening {args.model} from {args.weights}")
    model = build_model(args.model, args.weights, args.size)
    size = args.size or model.model_config.resolution
    check_size(model, size)
    class_names = list(model.class_names or [])
    print(f"  resolution {size}x{size}, {len(class_names)} class names in checkpoint")

    args.out.mkdir(parents=True, exist_ok=True)
    final = args.out / "model.onnx"

    # rfdetr always writes "<dir>/inference_model.onnx"; export into a temp dir
    # so a failed run cannot leave a half-written model.onnx behind.
    with tempfile.TemporaryDirectory() as tmp:
        print("Exporting to ONNX (this moves the model to CUDA — a GPU is required)")
        model.export(output_dir=tmp, shape=(size, size), batch_size=1,
                     opset_version=args.opset, verbose=args.verbose)
        produced = Path(tmp) / "inference_model.onnx"
        if not produced.exists():
            sys.exit(f"Export did not produce {produced}")
        shutil.move(str(produced), str(final))

    info = graph_info(final)
    nc = info["num_classes"] or len(class_names)
    names, how = resolve_class_names(class_names, nc)

    (args.out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (args.out / "metadata.json").write_text(json.dumps({
        "model": args.model,
        "weights": str(Path(args.weights).resolve()),
        "resolution": info["resolution"],
        "num_queries": info["num_queries"],
        "num_classes": nc,
        "class_name_mapping": how,
        "class_names": names,
    }, indent=2) + "\n", encoding="utf-8")

    size_mb = final.stat().st_size / 1e6
    print(f"\n✓ {final} ({size_mb:.0f} MB)")
    print(f"  resolution {info['resolution']}, {info['num_queries']} queries, {nc} classes")
    print(f"  class names: {how}")
    for i, name in enumerate(names[:8]):
        print(f"    [{i}] {name}")
    if len(names) > 8:
        print(f"    … {len(names) - 8} more (see classes.txt)")
    print("\n  classes.txt is line-per-index and purely cosmetic — edit it if a")
    print("  name looks wrong; the model itself is unaffected.")
    print("\nThe server picks this up automatically; verify with:")
    print("  python scripts/verify_rfdetr_onnx.py --image <some.jpg>")


if __name__ == "__main__":
    main()
