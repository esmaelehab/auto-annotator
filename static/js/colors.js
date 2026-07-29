// Explicit per-class colors (take priority over the formula). The golden-angle
// formula gave car (id 1, hue 137.5) and motorcyclist (id 6, hue 105) nearly the
// same green. These COCO category ids get distinct, well-separated colors that
// match the review-gallery legend.
const COLOR_OVERRIDES = {
  1: "#ff5252", // car          - red
  2: "#3ad07a", // bus          - green
  3: "#b06bff", // truck        - purple
  4: "#ffd54a", // pedestrian   - yellow
  5: "#ff9800", // cyclist      - orange
  6: "#2979ff", // motorcyclist - blue
};

// Per-class colors derived from the class id.
export function classColor(classId) {
  if (COLOR_OVERRIDES[classId]) return COLOR_OVERRIDES[classId];
  const hue = (classId * 137.5) % 360;
  return `hsl(${hue}, 70%, 55%)`;
}

export function classColorHex(classId) {
  return classColor(classId);
}
