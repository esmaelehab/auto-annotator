// Per-class colors derived from the class id.
export function classColor(classId) {
  const hue = (classId * 137.5) % 360;
  return `hsl(${hue}, 70%, 55%)`;
}

export function classColorHex(classId) {
  return classColor(classId);
}
