import { S } from "./state.js";
import { setStatus } from "./ui.js";
import { render } from "./render.js";
import { classColor } from "./colors.js";
import { getCategoryName } from "./categories.js";
import { saveAnnotations, updateBboxList } from "./annotations.js";

export function toggleClassFilter() {
  const body = document.getElementById("cfBody");
  const arrow = document.getElementById("cfArrow");
  body.classList.toggle("open");
  arrow.classList.toggle("open");
  if (body.classList.contains("open")) buildClassFilter();
}

export function buildClassFilter() {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  const container = document.getElementById("cfItems");

  const classIds = new Map(); // id → {name, count}
  bboxes.forEach((b) => {
    const id = b.class_id ?? 0;
    if (!classIds.has(id)) {
      classIds.set(id, { name: b.label || getCategoryName(id), count: 0 });
    }
    classIds.get(id).count++;
  });

  if (classIds.size === 0) {
    container.innerHTML = '<div style="padding:8px 10px;font-size:12px;color:#666;">No annotations</div>';
    document.getElementById("cfDeleteBtn").disabled = true;
    return;
  }

  let html = `<label class="class-filter-item" style="border-bottom:1px solid #333;font-weight:600;">
    <input type="checkbox" id="cfAll" onchange="cfToggleAll(this.checked)"> All (${bboxes.length})
  </label>`;

  const sorted = [...classIds.entries()].sort((a, b) => a[0] - b[0]);
  for (const [id, info] of sorted) {
    html += `<label class="class-filter-item">
      <input type="checkbox" class="cf-class-cb" value="${id}" onchange="cfUpdateBtn()">
      <span class="cf-color" style="background:${classColor(id)}"></span>
      ${info.name} (${info.count})
    </label>`;
  }
  container.innerHTML = html;
  cfUpdateBtn();
}

export function cfToggleAll(checked) {
  document.querySelectorAll(".cf-class-cb").forEach((cb) => (cb.checked = checked));
  cfUpdateBtn();
}

export function cfUpdateBtn() {
  const anyChecked = document.querySelectorAll(".cf-class-cb:checked").length > 0;
  const allCb = document.getElementById("cfAll");
  const allCbs = document.querySelectorAll(".cf-class-cb");
  if (allCb) allCb.checked = allCbs.length > 0 && document.querySelectorAll(".cf-class-cb:checked").length === allCbs.length;
  document.getElementById("cfDeleteBtn").disabled = !anyChecked;
}

export function deleteByClass() {
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];
  if (bboxes.length === 0) return;

  const selectedIds = new Set(
    [...document.querySelectorAll(".cf-class-cb:checked")].map((cb) => parseInt(cb.value))
  );
  if (selectedIds.size === 0) return;

  const toDelete = bboxes.filter((b) => selectedIds.has(b.class_id ?? 0)).length;
  const names = [...selectedIds].map((id) => getCategoryName(id)).join(", ");

  const skip = document.getElementById("skipConfirm").checked;
  if (!skip && !confirm(`Delete ${toDelete} annotation${toDelete > 1 ? "s" : ""} of class [${names}]?`)) return;

  S.annotations[filename] = bboxes.filter((b) => !selectedIds.has(b.class_id ?? 0));
  S.selectedBbox = -1;
  saveAnnotations();
  render();
  updateBboxList();
  buildClassFilter();
  setStatus(`Deleted ${toDelete} annotations of class [${names}]`);
}
