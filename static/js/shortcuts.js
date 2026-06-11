import { S } from "./state.js";
import { navigate } from "./directory.js";
import { deleteCurrentImage, moveCurrentImage } from "./images.js";
import { deleteBbox, updateBboxList } from "./annotations.js";
import { setZoom, resetZoom, resizeCanvas, clampPan } from "./transforms.js";
import { render } from "./render.js";
import { hideClassModal } from "./categories.js";

export function initShortcuts() {
  window.addEventListener("keydown", (e) => {
    // Ignore shortcuts while typing in a field.
    const tag = e.target.tagName.toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;

    if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") {
      navigate(-1);
    } else if (e.key === "ArrowRight" || e.key.toLowerCase() === "d") {
      if (e.shiftKey && e.key.toLowerCase() === "d") {
        deleteCurrentImage();
      } else {
        navigate(1);
      }
    } else if (e.key === "Delete") {
      if (e.shiftKey) {
        deleteCurrentImage();
      } else {
        deleteBbox(S.selectedBbox);
      }
    } else if (e.key.toLowerCase() === "m") {
      moveCurrentImage();
    } else if (e.key.toLowerCase() === "h") {
      const vm = document.getElementById("viewMode");
      const modes = ["show", "hover", "hide"];
      const nextIdx = (modes.indexOf(vm.value) + 1) % modes.length;
      vm.value = modes[nextIdx];
      render();
    } else if (e.key === "+" || e.key === "=") {
      setZoom(S.zoom * 1.25);
      render();
    } else if (e.key === "-" || e.key === "_") {
      setZoom(S.zoom / 1.25);
      render();
    } else if (e.key === "0") {
      resetZoom();
      render();
    } else if (e.key === "Escape") {
      if (document.getElementById("classModal").classList.contains("active")) {
        hideClassModal();
        return;
      }
      S.isDrawing = false;
      S.drawStart = null;
      S.drawCurrent = null;
      S.selectedBbox = -1;
      render();
      updateBboxList();
    }
  });

  window.addEventListener("resize", () => {
    if (S.currentImage) {
      resizeCanvas();
      clampPan();
      render();
    }
  });
}
