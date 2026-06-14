// SAM 3 point-prompt mode: click an object -> background mask -> bbox.
// The expensive image embedding runs on image open; each click only runs the
// fast decoder, so boxes come back near-instantly.
import { S } from "./state.js";
import { setStatus } from "./ui.js";
import { render } from "./render.js";
import { getSelectedClass } from "./categories.js";
import { saveAnnotations, updateBboxList } from "./annotations.js";
import * as api from "./api.js";

const STATUS_CLASS = {
  off: "offline", unavailable: "offline", error: "offline",
  loading: "vlm", working: "vlm", ready: "yolo",
};

function setSamStatus(s) {
  S.sam.status = s;
  const el = document.getElementById("samStatus");
  if (el) {
    el.textContent = s;
    el.className = `backend-indicator ${STATUS_CLASS[s] || "offline"}`;
  }
  const btn = document.getElementById("samToggleBtn");
  if (btn) btn.classList.toggle("btn-vlm", S.sam.on);
}

export function clearPending() {
  if (!S.sam) return;  // resilient to a stale cached state.js
  S.sam.pendingPoints = [];
  S.sam.pendingBox = null;
  S.sam.lastCommittedIndex = -1;
}

export async function initSam() {
  if (!S.sam) return;
  S.sam.autoCommit = localStorage.getItem("autoAnnotator_samAuto") !== "0";
  S.sam.multimask = localStorage.getItem("autoAnnotator_samMulti") === "1";
  const auto = document.getElementById("samAuto");
  const multi = document.getElementById("samMulti");
  if (auto) auto.checked = S.sam.autoCommit;
  if (multi) multi.checked = S.sam.multimask;
  try {
    const data = await (await api.samStatus()).json();
    S.sam.available = !!data.available;
    if (!data.available) setSamStatus("unavailable");
  } catch (e) {
    S.sam.available = false;
  }
}

export function setSamAuto(v) {
  S.sam.autoCommit = v;
  localStorage.setItem("autoAnnotator_samAuto", v ? "1" : "0");
  clearPending();
  render();
}

export function setSamMulti(v) {
  S.sam.multimask = v;
  localStorage.setItem("autoAnnotator_samMulti", v ? "1" : "0");
}

export function toggleSamMode() {
  if (!S.sam.available) {
    setStatus("SAM unavailable — run the server from sam3_env (torch + sam3).");
    return;
  }
  S.sam.on = !S.sam.on;
  clearPending();
  setSamStatus(S.sam.on ? "loading" : "off");
  if (S.sam.on) embedCurrent();
  render();
}

export async function embedCurrent() {
  if (!S.sam.on || !S.sam.available || S.images.length === 0) return;
  const filename = S.images[S.currentIndex];
  S.sam.ready = false;
  setSamStatus("loading");
  try {
    const data = await (await api.samEmbed(filename)).json();
    if (data.status === "ready") {
      S.sam.ready = true;
      setSamStatus("ready");
    } else {
      setSamStatus("unavailable");
      setStatus(`SAM unavailable: ${data.reason || "?"}`);
    }
  } catch (e) {
    setSamStatus("error");
  }
}

async function requestMask() {
  const filename = S.images[S.currentIndex];
  const points = S.sam.pendingPoints.map((p) => [p.x, p.y]);
  const labels = S.sam.pendingPoints.map((p) => p.label);
  const seq = ++S.sam.seq;
  setSamStatus("working");
  try {
    const res = await api.samPoint({ filename, points, labels, multimask: S.sam.multimask, seq });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`SAM: ${err.detail || res.statusText}`);
      setSamStatus("ready");
      return null;
    }
    const data = await res.json();
    if (data.seq !== S.sam.seq) return null;  // superseded by a newer click
    setSamStatus("ready");
    return data.box;
  } catch (e) {
    setStatus(`SAM error: ${e.message}`);
    setSamStatus("error");
    return null;
  }
}

function commitOrUpdate(box) {
  const filename = S.images[S.currentIndex];
  if (!S.annotations[filename]) S.annotations[filename] = [];
  const list = S.annotations[filename];
  if (S.sam.lastCommittedIndex >= 0 && list[S.sam.lastCommittedIndex]) {
    Object.assign(list[S.sam.lastCommittedIndex], box);  // refine in place (keep class)
  } else {
    const cls = getSelectedClass();
    list.push({ class_id: cls.class_id, label: cls.label, ...box });
    S.sam.lastCommittedIndex = list.length - 1;
  }
  S.sam.pendingBox = null;  // committed; preview not drawn
  saveAnnotations();
}

export function commitPending() {
  if (!S.sam.on || S.sam.autoCommit || !S.sam.pendingBox) return;
  const filename = S.images[S.currentIndex];
  if (!S.annotations[filename]) S.annotations[filename] = [];
  const cls = getSelectedClass();
  S.annotations[filename].push({ class_id: cls.class_id, label: cls.label, ...S.sam.pendingBox });
  clearPending();
  saveAnnotations();
  render();
  updateBboxList();
}

// Called from the canvas handler. pt is image-normalized {x, y}.
export async function handleSamClick(pt, negative) {
  if (!S.sam.available) { setStatus("SAM unavailable"); return; }
  if (S.images.length === 0) return;

  if (negative) {
    if (S.sam.pendingPoints.length === 0) return;  // nothing to refine yet
    S.sam.pendingPoints.push({ x: pt.x, y: pt.y, label: 0 });
  } else if (S.sam.autoCommit) {
    S.sam.pendingPoints = [{ x: pt.x, y: pt.y, label: 1 }];  // new object
    S.sam.lastCommittedIndex = -1;
  } else {
    S.sam.pendingPoints.push({ x: pt.x, y: pt.y, label: 1 });
  }
  render();

  const box = await requestMask();
  if (!box) { setStatus("SAM: no mask for that point"); return; }

  if (S.sam.autoCommit) {
    commitOrUpdate(box);
  } else {
    S.sam.pendingBox = box;  // preview until commit (Enter/Space)
  }
  render();
  updateBboxList();
}
