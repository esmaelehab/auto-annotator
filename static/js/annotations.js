import { S } from "./state.js";
import { render } from "./render.js";
import { classColor } from "./colors.js";
import { getCategoryName } from "./categories.js";
import { buildClassFilter } from "./classfilter.js";
import * as api from "./api.js";

export function deleteBbox(index) {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  if (index < 0 || index >= bboxes.length) return;

  bboxes.splice(index, 1);
  S.selectedBbox = -1;
  saveAnnotations();
  render();
  updateBboxList();
}

export async function saveAnnotations() {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  await api.putAnnotations(filename, bboxes);
}

export function updateBboxList() {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  const list = document.getElementById("bboxList");
  document.getElementById("bboxCount").textContent = `(${bboxes.length})`;

  // Refresh class filter if open.
  if (document.getElementById("cfBody").classList.contains("open")) buildClassFilter();

  list.innerHTML = bboxes.map((bbox, i) => {
    const conf = bbox.confidence ? `<span class="bbox-conf">${(bbox.confidence * 100).toFixed(0)}%</span>` : "";
    const label = bbox.label || getCategoryName(bbox.class_id || 0);
    const color = classColor(bbox.class_id || 0);
    const isSel = i === S.selectedBbox;

    let labelHtml;
    if (isSel && S.categories.length > 0) {
      const opts = S.categories.map((c) =>
        `<option value="${c.id}" ${c.id === (bbox.class_id ?? 0) ? "selected" : ""}>${c.name}</option>`
      ).join("");
      labelHtml = `<select class="bbox-reclass" onclick="event.stopPropagation()" onchange="reclassBbox(${i}, this.value)">${opts}</select>`;
    } else {
      labelHtml = `<span class="bbox-label">${label} #${i + 1}</span>`;
    }

    return `
    <div class="bbox-item ${isSel ? "selected" : ""}"
         onclick="selectBbox(${i})">
      <span class="bbox-color" style="background:${color}"></span>
      ${labelHtml}
      ${conf}
      <span class="bbox-delete" onclick="event.stopPropagation(); deleteBbox(${i})">✕</span>
    </div>
  `;
  }).join("");
}

export function reclassBbox(index, newClassId) {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  if (index < 0 || index >= bboxes.length) return;
  const id = parseInt(newClassId);
  bboxes[index].class_id = id;
  bboxes[index].label = getCategoryName(id);
  saveAnnotations();
  render();
  updateBboxList();
}

export function selectBbox(index) {
  S.selectedBbox = (S.selectedBbox === index) ? -1 : index;
  render();
  updateBboxList();
}
