import { S, canvas } from "./state.js";
import { canvasToImage, isInImage, clampPan, setZoom, pointInBbox } from "./transforms.js";
import { render } from "./render.js";
import { updateBboxList, saveAnnotations } from "./annotations.js";
import { getSelectedClass } from "./categories.js";

export function initCanvasInput() {
  canvas.addEventListener("mousedown", (e) => {
    if (!S.currentImage) return;

    // Middle mouse, or Shift/Alt + left, pans the view.
    if (e.button === 1 || (e.button === 0 && (e.shiftKey || e.altKey))) {
      e.preventDefault();
      S.isPanning = true;
      S.panStart = { x: e.clientX, y: e.clientY, startPanX: S.panX, startPanY: S.panY };
      canvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;

    const pt = canvasToImage(e);
    if (!isInImage(pt)) return;

    const viewMode = document.getElementById("viewMode").value;
    const filename = S.images[S.currentIndex];
    const bboxes = S.annotations[filename] || [];

    // Selecting an existing bbox is only allowed in "show"/"hover" modes.
    if (viewMode === "show" || viewMode === "hover") {
      for (let i = bboxes.length - 1; i >= 0; i--) {
        if (pointInBbox(pt, bboxes[i])) {
          S.selectedBbox = (S.selectedBbox === i) ? -1 : i;
          render();
          updateBboxList();
          return;
        }
      }
    }

    // Start drawing a new bbox (always works).
    S.isDrawing = true;
    S.hoveredBbox = -1;
    S.drawStart = pt;
    S.drawCurrent = pt;
    S.selectedBbox = -1;
    updateBboxList();
  });

  canvas.addEventListener("mousemove", (e) => {
    if (S.isPanning && S.panStart) {
      S.panX = S.panStart.startPanX + (e.clientX - S.panStart.x);
      S.panY = S.panStart.startPanY + (e.clientY - S.panStart.y);
      clampPan();
      render();
      return;
    }

    if (S.isDrawing) {
      const cur = canvasToImage(e);
      cur.x = Math.max(0, Math.min(1, cur.x));
      cur.y = Math.max(0, Math.min(1, cur.y));
      S.drawCurrent = cur;
      render();
      return;
    }

    // Hover detection.
    if (!S.currentImage) return;
    const viewMode = document.getElementById("viewMode").value;
    if (viewMode === "hide") {
      if (S.hoveredBbox !== -1) {
        S.hoveredBbox = -1;
        render();
      }
      return;
    }

    const pt = canvasToImage(e);
    const filename = S.images[S.currentIndex];
    const bboxes = S.annotations[filename] || [];
    let newHover = -1;
    for (let i = bboxes.length - 1; i >= 0; i--) {
      if (pointInBbox(pt, bboxes[i])) {
        newHover = i;
        break;
      }
    }

    if (newHover !== S.hoveredBbox) {
      S.hoveredBbox = newHover;
      render();
    }
  });

  canvas.addEventListener("mouseup", (e) => {
    if (S.isPanning) {
      S.isPanning = false;
      S.panStart = null;
      canvas.style.cursor = "crosshair";
      return;
    }
    if (!S.isDrawing || !S.drawStart) return;
    S.isDrawing = false;
    S.hoveredBbox = -1;

    const end = canvasToImage(e);
    end.x = Math.max(0, Math.min(1, end.x));
    end.y = Math.max(0, Math.min(1, end.y));

    const x1 = Math.min(S.drawStart.x, end.x);
    const y1 = Math.min(S.drawStart.y, end.y);
    const x2 = Math.max(S.drawStart.x, end.x);
    const y2 = Math.max(S.drawStart.y, end.y);

    const w = x2 - x1;
    const h = y2 - y1;

    // Ignore tiny accidental clicks.
    if (w < 0.005 || h < 0.005) {
      S.drawStart = null;
      S.drawCurrent = null;
      render();
      return;
    }

    const filename = S.images[S.currentIndex];
    if (!S.annotations[filename]) S.annotations[filename] = [];

    const selClass = getSelectedClass();
    S.annotations[filename].push({
      class_id: selClass.class_id,
      label: selClass.label,
      x_center: parseFloat(((x1 + x2) / 2).toFixed(6)),
      y_center: parseFloat(((y1 + y2) / 2).toFixed(6)),
      width: parseFloat(w.toFixed(6)),
      height: parseFloat(h.toFixed(6)),
    });

    S.selectedBbox = S.annotations[filename].length - 1;
    S.drawStart = null;
    S.drawCurrent = null;
    saveAnnotations();
    render();
    updateBboxList();
  });

  canvas.addEventListener("mouseleave", () => {
    if (S.isPanning) {
      S.isPanning = false;
      S.panStart = null;
      canvas.style.cursor = "crosshair";
    }
    if (S.hoveredBbox !== -1) {
      S.hoveredBbox = -1;
      render();
    }
  });

  canvas.addEventListener("wheel", (e) => {
    if (!S.currentImage) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    setZoom(S.zoom * factor, cx, cy);
    render();
  }, { passive: false });

  // Block the browser context menu so right-click stays available for future use.
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
}
