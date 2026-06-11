import { S, canvas, ctx } from "./state.js";
import { setStatus, updateUI } from "./ui.js";
import { render } from "./render.js";
import { loadImage } from "./directory.js";
import * as api from "./api.js";

export async function moveCurrentImage() {
  if (S.images.length === 0 || S.currentIndex < 0) return;
  const targetDir = document.getElementById("moveTarget").value.trim();
  if (!targetDir) {
    setStatus("Please set a target move directory first.");
    return;
  }
  const filename = S.images[S.currentIndex];

  try {
    const res = await api.moveFile(filename, targetDir);
    if (res.ok) {
      S.images.splice(S.currentIndex, 1);
      delete S.annotations[filename];
      delete S.annotationCounts[filename];

      setStatus(`Moved ${filename} successfully`);

      if (S.images.length === 0) {
        S.currentImage = null;
        render();
        updateUI();
      } else {
        if (S.currentIndex >= S.images.length) {
          S.currentIndex = S.images.length - 1;
        }
        loadImage(S.currentIndex);
      }
    } else {
      const err = await res.json().catch(() => ({}));
      setStatus(`Failed to move: ${err.detail || res.statusText}`);
    }
  } catch (e) {
    setStatus(`Error moving file: ${e.message}`);
  }
}

export async function deleteCurrentImage() {
  if (S.images.length === 0) return;
  const filename = S.images[S.currentIndex];
  const skip = document.getElementById("skipConfirm").checked;
  if (!skip && !confirm(`Delete "${filename}" and its labels from disk?\nThis cannot be undone.`)) return;

  try {
    const res = await api.deleteImage(filename);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`Delete failed: ${err.detail || res.statusText}`);
      return;
    }
    const data = await res.json();

    S.images.splice(S.currentIndex, 1);
    delete S.annotations[filename];
    delete S.annotationCounts[filename];

    if (S.images.length === 0) {
      S.currentImage = null;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      updateUI();
      setStatus("All images deleted");
      return;
    }

    if (S.currentIndex >= S.images.length) S.currentIndex = S.images.length - 1;
    loadImage(S.currentIndex);
    setStatus(`Deleted "${filename}" — ${data.remaining} images remaining`);
  } catch (e) {
    setStatus(`Delete error: ${e.message}`);
  }
}
