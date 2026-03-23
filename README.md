# Auto-Annotator

Web-based annotation tool for object detection. Supports YOLO (via Triton Inference Server) and VLM backends for auto-annotation, plus manual bounding box drawing and editing.

## Prerequisites

- Python 3.10+
- Docker with NVIDIA GPU support (`nvidia-docker`)
- A YOLO ONNX model (e.g. `best.onnx`)

## Installation

### 1. Clone and set up Python environment

```bash
cd /home/metaciti/auto-annotator
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up Triton model repository

Create the model directory structure:

```bash
mkdir -p /home/metaciti/rtdetr_finetuning/triton_models/yolo_person/1
```

Copy your ONNX model:

```bash
cp /path/to/best.onnx /home/metaciti/rtdetr_finetuning/triton_models/yolo_person/1/model.onnx
```

Create the Triton config file at `/home/metaciti/rtdetr_finetuning/triton_models/yolo_person/config.pbtxt`:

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

### 3. Start Triton Inference Server

```bash
docker run --gpus all -d --name triton_yolo \
  -p 8010:8000 -p 8011:8001 -p 8012:8002 \
  -v /home/metaciti/rtdetr_finetuning/triton_models:/models \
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
cd /home/metaciti/auto-annotator
source venv/bin/activate
python server.py
```

The server starts at **http://localhost:8889**.

## Usage

1. Open **http://localhost:8889** in your browser
2. Enter the path to your image directory (e.g. `/home/metaciti/rtdetr_finetuning/Globeye-datasets/images`)
3. Click **Load**
4. Select **YOLO** backend and adjust confidence threshold if needed
5. Click **Run YOLO** to auto-annotate all images

### Manual annotation

- **Click + drag** on the image to draw a bounding box
- **Click** on a bbox to select it (only when Show is checked)
- **Click the X** on a bbox label to delete it

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `A` / `Left Arrow` | Previous image |
| `D` / `Right Arrow` | Next image |
| `H` | Toggle show/hide existing bboxes |
| `Del` / `Backspace` | Delete selected bbox |
| `Esc` | Cancel current drawing |

### Show/Hide bboxes

- **Show unchecked (default)**: Clean image view for drawing. Existing bboxes are hidden and won't intercept mouse clicks.
- **Show checked**: All bboxes visible for review. When you start drawing, existing bboxes automatically fade so you can still see clearly.

### Annotations

Annotations are saved automatically as YOLO format `.txt` files in a `labels/` directory next to your images. They persist across server restarts.

```
# Format: class_id x_center y_center width height
0 0.332422 0.489931 0.037891 0.100694
```

## Stopping

```bash
# Stop the annotator
pkill -f "python server.py"

# Stop Triton
docker stop triton_yolo
```

## Restarting

```bash
# Start Triton (if container still exists)
docker start triton_yolo

# Or if removed, re-run the docker run command from step 3

# Start annotator
cd /home/metaciti/auto-annotator
source venv/bin/activate
python server.py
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

## Project structure

```
auto-annotator/
├── server.py          # FastAPI backend
├── inference.py       # YOLO & VLM inference clients
├── static/
│   └── index.html     # Frontend (single-page app)
├── requirements.txt
└── README.md
```
