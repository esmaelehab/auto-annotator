# Auto-Annotator

Web-based annotation tool for object detection. Supports **YOLO** and **COCO** annotation formats, with auto-annotation via YOLO (Triton Inference Server) and VLM backends, plus manual bounding box drawing and editing.

## Features

- **Dual format support**: Load, edit, and save annotations in both YOLO (`.txt`) and COCO (`.json`) formats
- **Auto-detection**: Automatically detects annotation format when loading a directory
- **Any class support**: Define custom classes for YOLO (persisted to `classes.txt`) or use categories from COCO JSON
- **Auto-annotation**: Run YOLO or VLM inference to auto-annotate all images
- **Manual annotation**: Click + drag to draw bounding boxes, select and delete existing ones
- **Per-class colors**: Each class gets a distinct color for easy visual identification
- **Smart navigation**: Skip to next/previous annotated image with ◄◄ / ►► buttons
- **Non-destructive COCO editing**: Edits save to `_annotations.coco.modified.json`, preserving the original file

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

**Save behavior**: Edits are saved to `_annotations.coco.modified.json` (the original file is never modified). On next load, the modified file is loaded if it exists.

### Manual Annotation

- **Click + drag** on the image to draw a bounding box
- **Select class** from the Class dropdown before drawing
- **Click** on a bbox to select it (when Show mode is active)
- **Click the ✕** on a bbox label to delete it
- Use **◄◄ / ►►** buttons to skip to next/previous annotated image

### Auto-Annotation (YOLO format only)

1. Select **YOLO** or **VLM** backend
2. Adjust confidence threshold if needed (YOLO)
3. Click **Run YOLO** / **Run VLM** to auto-annotate all images

> **Note**: Inference is only available when using YOLO annotation format.

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `A` / `Left Arrow` | Previous image |
| `D` / `Right Arrow` | Next image |
| `H` | Cycle view mode (Show → Hover → Hide) |
| `Del` / `Backspace` | Delete selected bbox |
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
├── server.py          # FastAPI backend (format-aware load/save, COCO/YOLO I/O)
├── inference.py       # YOLO & VLM inference clients (Triton gRPC)
├── static/
│   └── index.html     # Frontend (single-page app, canvas-based viewer)
├── requirements.txt
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve frontend |
| `POST` | `/api/load-directory` | Load images + annotations from path |
| `GET` | `/api/image/{filename}` | Serve an image file |
| `GET` | `/api/annotations/{filename}` | Get annotations for one image |
| `PUT` | `/api/annotations/{filename}` | Save annotations for one image |
| `GET` | `/api/annotation-counts` | Get bbox counts for all images |
| `GET` | `/api/categories` | Get current class categories |
| `POST` | `/api/set-categories` | Set class categories (writes `classes.txt` for YOLO) |
| `GET` | `/api/backends` | Check YOLO/VLM backend status |
| `POST` | `/api/infer` | Start inference job |
| `GET` | `/api/infer/status/{job_id}` | Poll inference progress |
