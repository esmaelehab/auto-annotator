import { S } from "./state.js";
import * as api from "./api.js";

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
  } else {
    status.textContent = "offline";
    status.className = "backend-indicator offline";
  }

  inferBtn.className = backend === "yolo" ? "btn btn-yolo" : "btn btn-vlm";
  inferBtn.textContent = backend === "yolo" ? "Run YOLO" : "Run VLM";

  confGroup.style.display = backend === "yolo" ? "flex" : "none";

  promptInput.style.opacity = backend === "vlm" ? "1" : "0.5";
  promptInput.placeholder = backend === "vlm"
    ? "VLM prompt..."
    : "Prompt not used for YOLO";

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
