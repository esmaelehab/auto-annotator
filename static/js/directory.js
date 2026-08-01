import { S } from "./state.js";
import { setStatus, updateUI } from "./ui.js";
import { render } from "./render.js";
import { resizeCanvas, updateZoomBadge } from "./transforms.js";
import { updateClassSelector, showClassModal } from "./categories.js";
import { updateFormatBadge, updateInferenceGating } from "./backends.js";
import { hideClassPopup } from "./classpopup.js";
import { clearPending, embedCurrent } from "./sam.js";
import * as api from "./api.js";

export async function loadDirectory() {
  const path = document.getElementById("dirPath").value.trim();
  if (!path) { setStatus("Enter a directory path"); return; }

  const selectedFormat = document.getElementById("formatSelect").value;
  const cocoPath = document.getElementById("cocoPath").value.trim();
  localStorage.setItem("autoAnnotator_cocoPath", cocoPath);
  setStatus("Loading directory...");

  try {
    const res = await api.loadDirectory(path, selectedFormat, cocoPath || null);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`Error: ${err.detail || res.statusText}`);
      return;
    }
    const data = await res.json();
    S.images = data.images || [];
    S.annotations = {};
    S.currentIndex = 0;

    S.annotationFormat = data.annotation_format || "yolo";
    document.getElementById("formatSelect").value = S.annotationFormat;
    updateFormatBadge(S.annotationFormat);

    S.categories = data.categories || [];
    updateClassSelector();
    updateInferenceGating();

    console.log("loadDirectory: loaded", S.images.length, "images, format:", S.annotationFormat, "categories:", S.categories.length);
    setStatus(`Loaded ${S.images.length} images (${S.annotationFormat.toUpperCase()} format, ${S.categories.length} classes)`);

    if (S.images.length > 0) loadImage(0);

    try {
      const countsRes = await api.fetchAnnotationCounts();
      const countsData = await countsRes.json();
      S.annotationCounts = countsData.counts || {};
      const totalAnnotated = countsData.total_annotated || 0;
      setStatus(`Loaded ${S.images.length} images (${S.annotationFormat.toUpperCase()} format, ${S.categories.length} classes, ${totalAnnotated} annotated)`);
    } catch (e) {
      console.error("Failed to load annotation counts:", e);
    }

    if (S.annotationFormat === "yolo" && S.categories.length === 0 && S.images.length > 0) {
      showClassModal();
    }
  } catch (e) {
    setStatus(`Connection error: ${e.message}`);
  }
}

export async function loadImage(index) {
  if (index < 0 || index >= S.images.length) {
    console.log("loadImage: invalid index", index, "images.length:", S.images.length);
    return;
  }
  S.currentIndex = index;
  S.selectedBbox = -1;
  hideClassPopup();
  clearPending();
  if (S.sam && S.sam.on) embedCurrent();  // background-embed the new image for SAM
  const filename = S.images[index];
  console.log("loadImage:", index, filename);

  try {
    const res = await api.fetchAnnotations(filename);
    const data = await res.json();
    S.annotations[filename] = data.annotations || [];
  } catch (e) {
    console.error("Failed to load annotations:", e);
    S.annotations[filename] = [];
  }
  updateUI();

  const img = new Image();
  img.onload = () => {
    S.currentImage = img;
    S.imgW = img.naturalWidth;
    S.imgH = img.naturalHeight;
    S.zoom = 1;
    S.panX = 0;
    S.panY = 0;
    resizeCanvas();
    updateZoomBadge();
    render();
  };
  img.onerror = (e) => {
    console.error("Failed to load image:", filename, e);
    setStatus(`Failed to load image: ${filename}`);
  };
  img.src = api.imageUrl(filename);
}

export function navigate(delta) {
  const newIndex = S.currentIndex + delta;
  if (newIndex >= 0 && newIndex < S.images.length) {
    loadImage(newIndex);
  } else {
    console.log("navigate: out of bounds", newIndex);
  }
}

export function navigateToAnnotated(direction) {
  const step = direction > 0 ? 1 : -1;
  let idx = S.currentIndex + step;
  while (idx >= 0 && idx < S.images.length) {
    const fn = S.images[idx];
    const count = S.annotationCounts[fn] || (S.annotations[fn] || []).length;
    if (count > 0) {
      loadImage(idx);
      return;
    }
    idx += step;
  }
  setStatus("No more annotated images in this direction");
}

export function jumpToImage() {
  let idx = parseInt(document.getElementById("imageIndex").value) - 1;
  if (isNaN(idx)) return;
  if (idx < 0) idx = 0;
  if (idx >= S.images.length) idx = S.images.length - 1;
  if (idx !== S.currentIndex) loadImage(idx);
}

// Jump to an image by (partial) filename, case-insensitive. Repeated Enter with
// the same query cycles to the NEXT match, so ambiguous queries still reach all
// hits. Reports "match k/n" so you know how many files matched.
export function searchByName() {
  const el = document.getElementById("nameSearch");
  const q = el.value.trim().toLowerCase();
  if (!q) return;
  const hits = [];
  for (let i = 0; i < S.images.length; i++) {
    if (S.images[i].toLowerCase().includes(q)) hits.push(i);
  }
  if (hits.length === 0) {
    setStatus(`No image matches "${q}"`);
    return;
  }
  // pick the first hit strictly after the current index (wrap around) so
  // pressing Enter again advances through the matches.
  const next = hits.find((i) => i > S.currentIndex);
  const idx = next !== undefined ? next : hits[0];
  loadImage(idx);
  const rank = hits.indexOf(idx) + 1;
  setStatus(`"${q}" → ${S.images[idx]}  (match ${rank}/${hits.length})`);
}
