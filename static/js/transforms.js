import { S, canvas, MIN_ZOOM, MAX_ZOOM } from "./state.js";

export function resizeCanvas() {
  const container = document.getElementById("canvasContainer");
  const cw = container.clientWidth;
  const ch = container.clientHeight;

  S.scale = Math.min(cw / S.imgW, ch / S.imgH);
  const drawW = S.imgW * S.scale;
  const drawH = S.imgH * S.scale;
  S.offsetX = (cw - drawW) / 2;
  S.offsetY = (ch - drawH) / 2;

  canvas.width = cw;
  canvas.height = ch;
}

export function getImgRect() {
  const baseW = S.imgW * S.scale;
  const baseH = S.imgH * S.scale;
  const dispW = baseW * S.zoom;
  const dispH = baseH * S.zoom;
  const drawX = S.offsetX - (dispW - baseW) / 2 + S.panX;
  const drawY = S.offsetY - (dispH - baseH) / 2 + S.panY;
  return { drawX, drawY, dispW, dispH };
}

export function clampPan() {
  if (S.zoom <= 1) {
    S.panX = 0;
    S.panY = 0;
    return;
  }
  const baseW = S.imgW * S.scale;
  const baseH = S.imgH * S.scale;
  const maxPanX = (baseW * S.zoom - baseW) / 2;
  const maxPanY = (baseH * S.zoom - baseH) / 2;
  S.panX = Math.max(-maxPanX, Math.min(maxPanX, S.panX));
  S.panY = Math.max(-maxPanY, Math.min(maxPanY, S.panY));
}

export function setZoom(newZoom, anchorCx, anchorCy) {
  newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, newZoom));
  if (newZoom === S.zoom) return;
  if (anchorCx == null) anchorCx = canvas.width / 2;
  if (anchorCy == null) anchorCy = canvas.height / 2;

  // Image-normalized point under the anchor before zoom change.
  const oldRect = getImgRect();
  const ptX = (anchorCx - oldRect.drawX) / oldRect.dispW;
  const ptY = (anchorCy - oldRect.drawY) / oldRect.dispH;

  S.zoom = newZoom;

  // Solve for pan that keeps that point under the anchor after zoom change.
  const baseW = S.imgW * S.scale;
  const baseH = S.imgH * S.scale;
  const dispW = baseW * S.zoom;
  const dispH = baseH * S.zoom;
  S.panX = anchorCx - ptX * dispW - S.offsetX + (dispW - baseW) / 2;
  S.panY = anchorCy - ptY * dispH - S.offsetY + (dispH - baseH) / 2;
  clampPan();
  updateZoomBadge();
}

export function resetZoom() {
  S.zoom = 1;
  S.panX = 0;
  S.panY = 0;
  updateZoomBadge();
}

export function updateZoomBadge() {
  const badge = document.getElementById("zoomBadge");
  if (!badge) return;
  badge.textContent = `${Math.round(S.zoom * 100)}%`;
  badge.style.display = S.zoom > 1.001 ? "inline-block" : "none";
}

export function canvasToImage(e) {
  const rect = canvas.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  const { drawX, drawY, dispW, dispH } = getImgRect();
  return { x: (cx - drawX) / dispW, y: (cy - drawY) / dispH };
}

export function isInImage(pt) {
  return pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1;
}

// Hit-test a normalized point against a bbox (normalized center format).
export function pointInBbox(pt, bbox) {
  const bx1 = bbox.x_center - bbox.width / 2;
  const by1 = bbox.y_center - bbox.height / 2;
  const bx2 = bbox.x_center + bbox.width / 2;
  const by2 = bbox.y_center + bbox.height / 2;
  return pt.x >= bx1 && pt.x <= bx2 && pt.y >= by1 && pt.y <= by2;
}

// ── Resize handles ───────────────────────────────────────────────────────────

export const HANDLE_PX = 8;        // grab radius around an edge/corner, in screen px
const MIN_BOX_SIZE = 0.004;        // normalized; a resize never shrinks below this

export const HANDLE_CURSOR = {
  nw: "nwse-resize", se: "nwse-resize",
  ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize",
  e: "ew-resize", w: "ew-resize",
};

// Return the handle id under `pt` for the given bbox, or null. The grab zone is
// a constant pixel radius, so it feels the same at any zoom level.
export function hitHandle(pt, bbox) {
  const { dispW, dispH } = getImgRect();
  const tx = HANDLE_PX / dispW;
  const ty = HANDLE_PX / dispH;
  const x1 = bbox.x_center - bbox.width / 2;
  const y1 = bbox.y_center - bbox.height / 2;
  const x2 = bbox.x_center + bbox.width / 2;
  const y2 = bbox.y_center + bbox.height / 2;

  const onLeft = Math.abs(pt.x - x1) <= tx;
  const onRight = Math.abs(pt.x - x2) <= tx;
  const onTop = Math.abs(pt.y - y1) <= ty;
  const onBottom = Math.abs(pt.y - y2) <= ty;
  const inX = pt.x >= x1 - tx && pt.x <= x2 + tx;
  const inY = pt.y >= y1 - ty && pt.y <= y2 + ty;

  // Corners take priority over edges.
  if (onLeft && onTop) return "nw";
  if (onRight && onTop) return "ne";
  if (onLeft && onBottom) return "sw";
  if (onRight && onBottom) return "se";
  if (onTop && inX) return "n";
  if (onBottom && inX) return "s";
  if (onLeft && inY) return "w";
  if (onRight && inY) return "e";
  return null;
}

// Apply a resize to `bbox` in place. `anchor` holds the box edges at drag start;
// only the edge(s) named by `handle` move, the opposite side stays fixed. The box
// may be dragged past its opposite edge (it flips) but never collapses to nothing.
export function resizeBbox(bbox, anchor, handle, px, py) {
  let x1 = anchor.x1, y1 = anchor.y1, x2 = anchor.x2, y2 = anchor.y2;
  if (handle.includes("w")) x1 = px;
  if (handle.includes("e")) x2 = px;
  if (handle.includes("n")) y1 = py;
  if (handle.includes("s")) y2 = py;

  let nx1 = Math.min(x1, x2), nx2 = Math.max(x1, x2);
  let ny1 = Math.min(y1, y2), ny2 = Math.max(y1, y2);
  if (nx2 - nx1 < MIN_BOX_SIZE) nx2 = nx1 + MIN_BOX_SIZE;
  if (ny2 - ny1 < MIN_BOX_SIZE) ny2 = ny1 + MIN_BOX_SIZE;

  bbox.x_center = parseFloat(((nx1 + nx2) / 2).toFixed(6));
  bbox.y_center = parseFloat(((ny1 + ny2) / 2).toFixed(6));
  bbox.width = parseFloat((nx2 - nx1).toFixed(6));
  bbox.height = parseFloat((ny2 - ny1).toFixed(6));
}
