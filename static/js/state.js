// Shared mutable application state. A single object so ES modules can read and
// write the same values without re-binding imported variables.
export const S = {
  images: [],
  currentIndex: 0,
  annotations: {},        // {filename: [{class_id, label, x_center, y_center, width, height}]}
  selectedBbox: -1,
  hoveredBbox: -1,
  currentImage: null,     // HTMLImageElement
  backends: { yolo: { available: false }, rfdetr: { available: false }, vlm: { available: false } },
  categories: [],         // [{id, name}, ...]
  annotationFormat: "yolo",
  annotationCounts: {},   // {filename: count} — pre-loaded on directory load

  // Drawing
  isDrawing: false,
  drawStart: null,        // {x, y} in image-normalized coords (0-1)
  drawCurrent: null,

  // Resizing an existing bbox by dragging an edge/corner handle
  isResizing: false,
  resizeHandle: null,     // 'nw','n','ne','e','se','s','sw','w'
  resizeIndex: -1,        // index of the bbox being resized
  resizeAnchor: null,     // {x1,y1,x2,y2} edges at drag start (opposite side stays fixed)

  // Canvas scaling
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  imgW: 0,
  imgH: 0,

  // Zoom / pan
  zoom: 1,
  panX: 0,
  panY: 0,
  isPanning: false,
  panStart: null,

  // Inference polling
  pollInterval: null,

  // SAM 3 point mode
  sam: {
    on: false,             // point mode active
    available: false,      // backend importable (torch+sam3)
    ready: false,          // current image embedded
    status: "off",         // off | loading | ready | unavailable | working
    autoCommit: true,      // 1-click auto-commit (configurable)
    multimask: false,      // configurable
    pendingPoints: [],     // [{x, y, label}] normalized, for the current object
    pendingBox: null,      // live preview box (multi-click mode)
    lastCommittedIndex: -1, // index of the auto-committed box (for shift-refine)
    seq: 0,                // request sequence (latest-wins)
  },
};

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 20;

export const canvas = document.getElementById("canvas");
export const ctx = canvas.getContext("2d");
