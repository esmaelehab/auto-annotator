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
