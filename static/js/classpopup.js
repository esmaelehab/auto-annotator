// Floating class picker shown beside a bbox when it is clicked on the canvas,
// so a class can be assigned without going to the sidebar.
import { S } from "./state.js";
import { classColor } from "./colors.js";
import { reclassBbox } from "./annotations.js";

let popupEl = null;

function ensureEl() {
  if (popupEl) return popupEl;
  popupEl = document.createElement("div");
  popupEl.className = "class-popup";
  // Keep clicks inside the popup from reaching the canvas.
  popupEl.addEventListener("mousedown", (e) => e.stopPropagation());
  document.body.appendChild(popupEl);
  return popupEl;
}

export function hideClassPopup() {
  if (popupEl) popupEl.style.display = "none";
}

export function isClassPopupOpen() {
  return !!popupEl && popupEl.style.display === "block";
}

export function showClassPopup(bboxIndex, clientX, clientY) {
  if (!S.categories || S.categories.length === 0) return; // nothing to pick
  const bboxes = S.annotations[S.images[S.currentIndex]] || [];
  const bbox = bboxes[bboxIndex];
  if (!bbox) return;
  const currentId = bbox.class_id ?? 0;

  const el = ensureEl();
  el.innerHTML =
    '<div class="class-popup-header">Set class</div>' +
    S.categories.map((c) => `
      <div class="class-popup-item ${c.id === currentId ? "active" : ""}" data-id="${c.id}">
        <span class="cp-color" style="background:${classColor(c.id)}"></span>
        <span class="cp-name">${c.name}</span>
      </div>`).join("");

  el.querySelectorAll(".class-popup-item").forEach((item) => {
    item.addEventListener("click", (e) => {
      e.stopPropagation();
      reclassBbox(bboxIndex, parseInt(item.dataset.id));
      hideClassPopup();
    });
  });

  // Show off-screen first to measure, then clamp inside the viewport.
  el.style.display = "block";
  el.style.visibility = "hidden";
  el.style.left = "0px";
  el.style.top = "0px";
  const rect = el.getBoundingClientRect();
  let x = clientX + 12;
  let y = clientY + 12;
  if (x + rect.width > window.innerWidth) x = window.innerWidth - rect.width - 8;
  if (y + rect.height > window.innerHeight) y = window.innerHeight - rect.height - 8;
  el.style.left = Math.max(4, x) + "px";
  el.style.top = Math.max(4, y) + "px";
  el.style.visibility = "visible";
}
