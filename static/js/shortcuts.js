import { S } from "./state.js";
import { navigate } from "./directory.js";
import { deleteCurrentImage, moveCurrentImage } from "./images.js";
import { deleteBbox, updateBboxList } from "./annotations.js";
import { setZoom, resetZoom, resizeCanvas, clampPan } from "./transforms.js";
import { render } from "./render.js";
import { hideClassModal } from "./categories.js";
import { hideClassPopup } from "./classpopup.js";
import { toggleSamMode, commitPending, clearPending } from "./sam.js";

export function initShortcuts() {
  window.addEventListener("keydown", (e) => {
    // Ignore shortcuts while typing in a field.
    const tag = e.target.tagName.toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;

    hideClassPopup();  // keyboard interaction dismisses the class picker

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
    } else if (e.key.toLowerCase() === "s") {
      toggleSamMode();
    } else if ((e.key === "Enter" || e.key === " ") && S.sam && S.sam.on && !S.sam.autoCommit) {
      e.preventDefault();
      commitPending();  // commit the pending SAM object (multi-click mode)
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
      clearPending();  // also cancel any pending SAM object
      render();
      updateBboxList();
    }
  });

  window.addEventListener("resize", () => {
    hideClassPopup();
    if (S.currentImage) {
      resizeCanvas();
      clampPan();
      render();
    }
  });
}
