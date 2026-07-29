"""Download the SAM3-Tracker ONNX models used by the ONNX/TensorRT backend.

Models come from the usls release (jamjamjon/assets, tag `sam3`) — the same
files usls' Sam3Tracker consumes. Default is the fp16 pair (good accuracy/speed
on a recent NVIDIA GPU). Pass --dtype to pick another precision.

  python scripts/download_sam3_models.py                 # fp16 (default)
  python scripts/download_sam3_models.py --dtype q4f16   # smallest
  python scripts/download_sam3_models.py --dtype full    # full precision

Files land in models/sam3/ (gitignored). The backend (app/sam_onnx.py) looks
there by default; override with SAM_MODEL_DIR / SAM_ENCODER_FILE / SAM_DECODER_FILE.
"""

import argparse
import urllib.request
from pathlib import Path

BASE = "https://github.com/jamjamjon/assets/releases/download/sam3"
DEST = Path(__file__).resolve().parent.parent / "models" / "sam3"

# dtype -> (encoder suffix, decoder suffix)
SUFFIX = {
    "fp16": "-fp16",
    "q4f16": "-q4f16",
    "q8": "-q8",
    "bnb4": "-bnb4",
    "full": "",
}


def fetch(name: str):
    dest = DEST / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ✓ {name} (exists, {dest.stat().st_size/1e6:.0f} MB)")
        return
    url = f"{BASE}/{name}"
    print(f"  ↓ {name} …", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    print(f"  ✓ {name} ({dest.stat().st_size/1e6:.0f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=list(SUFFIX))
    ap.add_argument("--demo", action="store_true", help="also fetch demo.jpg")
    args = ap.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    s = SUFFIX[args.dtype]
    print(f"Downloading SAM3-Tracker ONNX ({args.dtype}) -> {DEST}")
    fetch(f"tracker-vision-encoder{s}.onnx")
    fetch(f"tracker-prompt-encoder-mask-decoder{s}.onnx")
    fetch("processor_config.json")
    if args.demo:
        fetch("demo.jpg")

    enc = f"tracker-vision-encoder{s}.onnx"
    dec = f"tracker-prompt-encoder-mask-decoder{s}.onnx"
    print("\nDone. If you used a non-fp16 dtype, point the backend at it:")
    print(f"  export SAM_ENCODER_FILE={enc}")
    print(f"  export SAM_DECODER_FILE={dec}")


if __name__ == "__main__":
    main()
