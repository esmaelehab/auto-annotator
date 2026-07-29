# Auto-Annotator

Web-based annotation tool for object detection. Supports **YOLO** and **COCO** annotation formats, with auto-annotation via YOLO (Triton Inference Server) and VLM backends, plus manual bounding box drawing and editing.

## Features

- **Dual format support**: Load, edit, and save annotations in both YOLO (`.txt`) and COCO (`.json`) formats
- **Auto-detection**: Automatically detects annotation format when loading a directory
- **Any class support**: Define custom classes for YOLO (persisted to `classes.txt`) or use categories from COCO JSON
- **Auto-annotation**: Run YOLO or VLM inference to auto-annotate all images (YOLO **and** COCO)
- **Manual annotation**: Click + drag to draw bounding boxes, select, reclass, and delete existing ones
- **Bulk + image ops**: Delete-by-class, delete image, and move image to another dataset — all format-aware
- **Per-class colors**: Each class gets a distinct color for easy visual identification
- **Smart navigation**: Skip to next/previous annotated image with ◄◄ / ►► buttons
- **Non-destructive COCO editing**: Edits (boxes, categories, inference, moves) save to `_annotations.coco.modified.json`, preserving the original file

## Prerequisites

- Python 3.10+
- Docker with NVIDIA GPU support (`nvidia-docker`) — for auto-annotation backends
- A YOLO ONNX model (e.g. `best.onnx`) — for YOLO inference backend

## Installation

### 1. Clone and set up Python environment

```bash
cd /path/to/auto-annotator
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up Triton model repository (optional, for auto-annotation)

Create the model directory structure:

```bash
mkdir -p triton_models/yolo_person/1
cp /path/to/best.onnx triton_models/yolo_person/1/model.onnx
```

Create the Triton config file at `triton_models/yolo_person/config.pbtxt`:

```
name: "yolo_person"
platform: "onnxruntime_onnx"
max_batch_size: 0

input [
  {
    name: "images"
    data_type: TYPE_FP16
    dims: [ -1, 3, -1, -1 ]
  }
]

output [
  {
    name: "output0"
    data_type: TYPE_FP16
    dims: [ -1, -1, -1 ]
  }
]

instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]
```

### 3. Start Triton Inference Server (optional)

```bash
docker run --gpus all -d --name triton_yolo \
  -p 8010:8000 -p 8011:8001 -p 8012:8002 \
  -v $(pwd)/triton_models:/models \
  nvcr.io/nvidia/tritonserver:25.03-py3 \
  tritonserver --model-repository=/models
```

Verify the model is loaded:

```bash
docker logs triton_yolo 2>&1 | grep -A5 "Model"
# Should show: yolo_person | 1 | READY
```

### 4. Start the auto-annotator

```bash
source venv/bin/activate
python server.py
```

The server starts at **http://localhost:8889**.

> **For SAM 3 point mode**, run the server from an environment that has `torch` +
> `sam3` + the weights (e.g. the `sam3_env` conda env, which also needs
> `pip install 'tritonclient[grpc]'`):
> ```bash
> /path/to/miniconda3/envs/sam3_env/bin/python server.py
> ```
> Everything else works the same; without these deps the app still runs and SAM
> mode reports `unavailable`.

## Usage

1. Open **http://localhost:8889** in your browser
2. Enter the path to your dataset directory
3. Click **Load** — the format is auto-detected (YOLO or COCO)
4. Browse images and review/edit annotations

### Annotation Formats

#### YOLO Format

Expected directory structure:

```
dataset/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
├── labels/
│   ├── image1.txt
│   ├── image2.txt
│   └── classes.txt    ← class names, one per line
```

Label file format (one line per bbox):
```
# class_id x_center y_center width height (all normalized 0-1)
0 0.332422 0.489931 0.037891 0.100694
```

`classes.txt` format (line number = class ID):
```
person
car
truck
```

If no `classes.txt` exists, you'll be prompted to define classes on first load.

#### COCO Format

Expected directory structure:

```
dataset/
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── _annotations.coco.json
```

The tool reads standard COCO JSON with `categories`, `images`, and `annotations` fields. Bounding boxes use COCO's `[x, y, width, height]` pixel format and are automatically converted for display.

**Save behavior**: Edits are saved next to the source JSON as `<source-name>.modified.json` — e.g. editing `train_detection.enriched.json` writes `train_detection.enriched.modified.json` (auto-detected `_annotations.coco.json` → `_annotations.coco.modified.json`). The original file is never modified. On next load the modified sibling is preferred, so each train/val/test split resumes its own edits automatically and the source stays identifiable. Drawing/deleting boxes, editing categories, running inference, and moving an image all write back to this file. Moving an image transfers its image entry and annotations into the target dataset's COCO file (created if absent).

You can also load a COCO JSON from **any path** via the optional "COCO JSON path" field (the images still come from the loaded directory); the same `<source-name>.modified.json` rule applies next to that file.

### Manual Annotation

- **Click + drag** on the image to draw a bounding box
- **Select class** from the Class dropdown before drawing
- **Click** on a bbox to select it (when Show mode is active)
- **Click the ✕** on a bbox label to delete it
- Use **◄◄ / ►►** buttons to skip to next/previous annotated image

### Auto-Annotation

1. Select **YOLO** or **VLM** backend
2. Adjust confidence threshold if needed (YOLO)
3. Click **Run YOLO** / **Run VLM** to auto-annotate all images

Inference works for both YOLO and COCO datasets — results persist in the active format (`.txt` for YOLO, `_annotations.coco.modified.json` for COCO).

> **Note**: When running a YOLO/VLM model against a COCO dataset, align your categories first — the detector's class ids are written straight through as COCO `category_id`s (unknown ids are added as `class_<id>`).

### SAM 3 point annotation (interactive)

Click an object and SAM 3 segments it in the background, converts the mask to a
bounding box, and adds it with your currently selected class — no "Run Inference"
press needed.

- Toggle **🪄 SAM** in the toolbar (or press `S`). The badge shows `loading → ready`.
- **Left-click** an object → instant box (the image embedding is precomputed in the
  background on open, so each click only runs the fast decoder).
- **Shift-click / right-click** = remove a region (negative point) to refine.
- **1-click** toggle (default on): each click commits a box immediately. Turn it off to
  place several points on one object and commit with **Enter/Space** (**Esc** cancels).
- **multimask** toggle: let SAM return multiple candidates and keep the highest-scoring.
- In SAM mode, pan with **middle-drag or Alt+drag** (Shift-left is a negative point); switch
  back to Draw mode to select/reclass existing boxes.

#### SAM 3 backends (PyTorch vs ONNX/TensorRT)

SAM mode has two interchangeable backends behind `app/sam.py`, picked by the
`SAM_BACKEND` env var (`auto` | `onnx` | `pytorch`; default `auto`):

| Backend | Module | Runtime | Load | Embed (warm) | Decode (warm) |
|---------|--------|---------|------|--------------|----------------|
| **ONNX / TensorRT** (default when present) | `app/sam_onnx.py` | onnxruntime-gpu, EP order **TensorRT → CUDA → CPU** | ~3.8 s | ~0.17 s | ~10 ms |
| **PyTorch** (fallback) | `app/sam_pytorch.py` | `torch` + `facebookresearch/sam3` | ~17 s | ~0.39 s | ~21 ms |

The ONNX backend is a faithful port of usls' `Sam3Tracker` ([jamjamjon/usls](https://github.com/jamjamjon/usls)).
It runs the two SAM3-Tracker ONNX models from the usls release
(`jamjamjon/assets` tag `sam3`): a heavy `tracker-vision-encoder` (the per-image
embedding) and a light `tracker-prompt-encoder-mask-decoder` (per click). Both
produce **identical boxes**; the ONNX path is ~2× faster and starts ~4× quicker.

```bash
# 1) deps (into the server's environment) — or reuse sam3_env, which has them
pip install -r requirements-sam-onnx.txt
# 2) models -> models/sam3/  (gitignored)
python scripts/download_sam3_models.py            # fp16 tracker pair
# 3) run the server with that interpreter; SAM_BACKEND=auto picks ONNX
```

`app/sam_onnx.py` makes the CUDA/cuDNN libs from the `nvidia-*` (and torch)
wheels reachable automatically — `dlopen`/`RTLD_GLOBAL` on Linux,
`os.add_dll_directory` on **Windows** — so the CUDA EP works regardless of how
the server is launched, with no manual `LD_LIBRARY_PATH`/`PATH` edits. (On
Windows, `pip install -r requirements-sam-onnx.txt` then just works; or install
the CUDA 12.x Toolkit + cuDNN 9.x and put their `bin` on `PATH`.) To enable the
literal **TensorRT** EP, install the
TensorRT 10.x libs (`pip install tensorrt-cu12`) and set `SAM_TRT=1`; the first
inference then builds an engine cached under `models/sam3/trt_cache/`.

**PyTorch backend requirements:** needs `torch` + the `sam3` package + the
weights (HF cache `facebook/sam3`) available to the **server process** — see
`requirements-sam.txt`. Without either backend the app still runs and the SAM
badge reads `unavailable`. SAM mode and batch (Triton) inference are assumed not
to run at the same time (shared GPU/VRAM).

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `A` / `Left Arrow` | Previous image |
| `D` / `Right Arrow` | Next image |
| `H` | Cycle view mode (Show → Hover → Hide) |
| `Del` | Delete selected bbox |
| `Shift+Del` / `Shift+D` | Delete current image + labels |
| `M` | Move current image (+ annotations) to target dir |
| `S` | Toggle SAM 3 point mode |
| `Enter` / `Space` | Commit pending SAM object (multi-click mode) |
| `Wheel` / `+` / `-` / `0` | Zoom in / out / reset |
| `Middle-drag` / `Shift+drag` | Pan |
| `Esc` | Cancel drawing / close modal |

### View Modes

- **Show All**: All bboxes visible. Click to select, click ✕ to delete.
- **Hover Only**: Bboxes appear on mouse hover. Minimizes visual clutter.
- **Hide All**: Clean image view for drawing. Existing bboxes won't intercept clicks.

## Stopping

```bash
# Stop the annotator
pkill -f "python server.py"

# Stop Triton (if running)
docker stop triton_yolo
```

## Configuration

Backend URLs are configured in `inference.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `YOLO_TRITON_URL` | `localhost:8011` | Triton gRPC port for YOLO |
| `YOLO_MODEL_NAME` | `yolo_person` | Model name in Triton |
| `YOLO_INPUT_SIZE` | `1280` | Input resolution for preprocessing |
| `YOLO_CONF_THRESHOLD` | `0.25` | Default confidence threshold |
| `VLM_TRITON_URL` | `localhost:8001` | Triton gRPC port for VLM |
| `VLM_MODEL_NAME` | `vlm_FP8` | VLM model name in Triton |

## Project Structure

```
auto-annotator/
├── server.py              # Entrypoint shim (python server.py / uvicorn server:app)
├── app/                   # Backend package
│   ├── main.py            # FastAPI app wiring (mounts static, includes routers)
│   ├── state.py           # AppState — shared in-memory state
│   ├── models.py          # Pydantic request models
│   ├── geometry.py        # Pure coordinate conversions (COCO/YOLO ↔ internal)
│   ├── paths.py           # Dataset path helpers + format detection
│   ├── inference.py       # YOLO & VLM inference clients (Triton gRPC)
│   ├── sam.py             # SAM 3 point-prompt backend (lazy, in-process)
│   ├── formats/           # Format adapters behind a common interface
│   │   ├── base.py        # FormatAdapter (load/save/delete/move/infer/categories)
│   │   ├── yolo.py        # YOLO adapter + .txt / classes.txt I/O
│   │   └── coco.py        # COCO adapter + JSON I/O
│   └── routes/            # Thin API layer (directory, annotations, categories, inference)
├── static/
│   ├── index.html         # Markup only
│   ├── css/               # base, toolbar, layout, sidebar, modal
│   └── js/                # Native ES modules (no build step) — see main.js
├── tests/                 # pytest suite (conversions, I/O, API, COCO parity)
├── requirements.txt
├── requirements-dev.txt   # adds pytest + httpx
└── README.md
```

The frontend uses **native ES modules** loaded via `<script type="module">` — no bundler or
npm step. `app/formats/` is the seam that keeps YOLO and COCO logic separate behind one
adapter interface, so route handlers never branch on the active format.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve frontend |
| `POST` | `/api/load-directory` | Load images + annotations from path |
| `GET` | `/api/image/{filename}` | Serve an image file |
| `DELETE` | `/api/image/{filename}` | Delete an image + its annotations (format-aware) |
| `GET` | `/api/annotations/{filename}` | Get annotations for one image |
| `PUT` | `/api/annotations/{filename}` | Save annotations for one image |
| `GET` | `/api/annotation-counts` | Get bbox counts for all images |
| `POST` | `/api/move-file` | Move an image + its annotations to a target dataset |
| `GET` | `/api/categories` | Get current class categories |
| `POST` | `/api/set-categories` | Set class categories (writes `classes.txt` for YOLO, modified JSON for COCO) |
| `GET` | `/api/backends` | Check YOLO/VLM backend status |
| `POST` | `/api/infer` | Start inference job |
| `GET` | `/api/infer/status/{job_id}` | Poll inference progress |
| `GET` | `/api/sam/status` | SAM availability / embed status |
| `POST` | `/api/sam/embed` | Precompute the image embedding (background) |
| `POST` | `/api/sam/point` | Point prompt → mask → bbox (uses cached embedding) |

## Development

```bash
source venv/bin/activate
pip install -r requirements-dev.txt
pytest                      # runs the backend test suite
```

The tests cover the coordinate conversions, YOLO/COCO file I/O, every endpoint, and the
COCO parity features (move, inference persistence, category persistence). They mock the
Triton backends, so no GPU or inference server is required.
