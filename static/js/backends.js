import { S } from "./state.js";
import * as api from "./api.js";

// Per-backend toolbar presentation. Adding a backend is one entry here plus an
// <option> in index.html and a .btn-*/.backend-indicator.* pair in toolbar.css.
const BACKEND_UI = {
  yolo:   { cls: "btn-yolo",   label: "Run YOLO",    showConf: true,  usesPrompt: false },
  rfdetr: { cls: "btn-rfdetr", label: "Run RF-DETR", showConf: true,  usesPrompt: false },
  vlm:    { cls: "btn-vlm",    label: "Run VLM",     showConf: false, usesPrompt: true },
};

export async function checkBackends() {
  try {
    const res = await api.fetchBackends();
    S.backends = await res.json();
    updateBackendUI();
  } catch (e) {
    console.error("Failed to check backends:", e);
  }
}

export function updateBackendUI() {
  const select = document.getElementById("backendSelect");
  const status = document.getElementById("backendStatus");
  const inferBtn = document.getElementById("inferBtn");
  const confGroup = document.getElementById("confGroup");
  const promptInput = document.getElementById("promptInput");

  const backend = select.value;
  const info = S.backends[backend] || {};

  if (info.available) {
    status.textContent = "online";
    status.className = `backend-indicator ${backend}`;
    status.title = info.provider ? `provider: ${info.provider}` : "";
  } else {
    status.textContent = "offline";
    status.className = "backend-indicator offline";
    // Local backends report why (missing model file, no onnxruntime, load error).
    status.title = info.reason || info.error || "";
  }

  const ui = BACKEND_UI[backend] || BACKEND_UI.vlm;

  inferBtn.className = `btn ${ui.cls}`;
  inferBtn.textContent = ui.label;

  confGroup.style.display = ui.showConf ? "flex" : "none";

  promptInput.style.opacity = ui.usesPrompt ? "1" : "0.5";
  promptInput.placeholder = ui.usesPrompt
    ? "VLM prompt..."
    : `Prompt not used for ${backend.toUpperCase()}`;

  updateInferenceGating();
}

export function updateInferenceGating() {
  // Inference is supported for both YOLO and COCO datasets.
  const inferBtn = document.getElementById("inferBtn");
  inferBtn.disabled = S.images.length === 0;
  inferBtn.title = "";
}

export function onBackendChange() {
  updateBackendUI();
}

export function onFormatChange() {
  const fmt = document.getElementById("formatSelect").value;
  updateFormatBadge(fmt);
  // The format takes effect on the next directory load.
}

export function updateFormatBadge(fmt) {
  const badge = document.getElementById("formatBadge");
  badge.textContent = fmt.toUpperCase();
  badge.className = `format-badge ${fmt}`;
}

export function updateConfValue() {
  const val = document.getElementById("confSlider").value;
  document.getElementById("confValue").textContent = val;
}
