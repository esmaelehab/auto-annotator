import { S, canvas, ctx } from "./state.js";
import { getImgRect } from "./transforms.js";
import { classColor } from "./colors.js";
import { getSelectedClass } from "./categories.js";

export function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!S.currentImage) return;

  const { drawX, drawY, dispW, dispH } = getImgRect();
  ctx.drawImage(S.currentImage, drawX, drawY, dispW, dispH);

  const viewMode = document.getElementById("viewMode").value;
  const filename = S.images[S.currentIndex];
  const bboxes = S.annotations[filename] || [];

  const shouldDrawAny = viewMode !== "hide" || S.isDrawing;

  if (shouldDrawAny) {
    bboxes.forEach((bbox, i) => {
      const isSelected = i === S.selectedBbox;
      const isHovered = i === S.hoveredBbox;

      if (viewMode === "hide" && !S.isDrawing) return;
      if (viewMode === "hover" && !isHovered && !isSelected && !S.isDrawing) return;

      let opacity = 0.45;
      if (isSelected || isHovered) opacity = 1.0;
      if (S.isDrawing && !isSelected && !isHovered) opacity = 0.15;

      ctx.save();
      ctx.globalAlpha = opacity;

      const x1 = drawX + (bbox.x_center - bbox.width / 2) * dispW;
      const y1 = drawY + (bbox.y_center - bbox.height / 2) * dispH;
      const w = bbox.width * dispW;
      const h = bbox.height * dispH;

      const color = isSelected ? "#e94560" : (isHovered ? "#ffdd57" : classColor(bbox.class_id || 0));

      ctx.strokeStyle = color;
      ctx.lineWidth = (isSelected || isHovered) ? 3 : 2;
      ctx.strokeRect(x1, y1, w, h);

      ctx.fillStyle = color;
      ctx.globalAlpha = opacity * 0.08;
      ctx.fillRect(x1, y1, w, h);

      // Resize handles on the selected box (8 squares: corners + edge midpoints).
      if (isSelected) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = "#e94560";
        ctx.lineWidth = 1.5;
        const hs = 4;
        const xs = [x1, x1 + w / 2, x1 + w];
        const ys = [y1, y1 + h / 2, y1 + h];
        for (const hx of xs) {
          for (const hy of ys) {
            if (hx === x1 + w / 2 && hy === y1 + h / 2) continue; // skip center
            ctx.fillRect(hx - hs, hy - hs, hs * 2, hs * 2);
            ctx.strokeRect(hx - hs, hy - hs, hs * 2, hs * 2);
          }
        }
      }

      ctx.restore();
    });
  }

  // Draw rubber-band rect while drawing.
  if (S.isDrawing && S.drawStart && S.drawCurrent) {
    const selClass = getSelectedClass();
    const drawColor = classColor(selClass.class_id);

    const x1 = drawX + S.drawStart.x * dispW;
    const y1 = drawY + S.drawStart.y * dispH;
    const x2 = drawX + S.drawCurrent.x * dispW;
    const y2 = drawY + S.drawCurrent.y * dispH;

    ctx.strokeStyle = drawColor;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);

    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = drawColor;
    const labelW = ctx.measureText(selClass.label).width + 8;
    ctx.fillRect(Math.min(x1, x2), Math.min(y1, y2) - 18, labelW, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(selClass.label, Math.min(x1, x2) + 2, Math.min(y1, y2) - 5);
  }

  // SAM point-mode preview: pending box (dashed) + click points.
  if (S.sam && S.sam.on) {
    if (S.sam.pendingBox) {
      const b = S.sam.pendingBox;
      const bx = drawX + (b.x_center - b.width / 2) * dispW;
      const by = drawY + (b.y_center - b.height / 2) * dispH;
      ctx.save();
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(bx, by, b.width * dispW, b.height * dispH);
      ctx.setLineDash([]);
      ctx.restore();
    }
    for (const p of S.sam.pendingPoints) {
      const px = drawX + p.x * dispW;
      const py = drawY + p.y * dispH;
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fillStyle = p.label === 1 ? "#37e26b" : "#ff5252";
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }
}
