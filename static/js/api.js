// Centralized backend calls. Each returns the raw fetch Response so callers
// keep their existing res.ok / error-detail handling.
const JSON_HEADERS = { "Content-Type": "application/json" };

export const imageUrl = (filename) => `/api/image/${filename}`;

export function loadDirectory(path, annotation_format, coco_path) {
  return fetch("/api/load-directory", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ path, annotation_format, coco_path }),
  });
}

export function fetchAnnotations(filename) {
  return fetch(`/api/annotations/${filename}`);
}

export function putAnnotations(filename, annotations) {
  return fetch(`/api/annotations/${filename}`, {
    method: "PUT",
    headers: JSON_HEADERS,
    body: JSON.stringify({ annotations }),
  });
}

export function fetchAnnotationCounts() {
  return fetch("/api/annotation-counts");
}

export function setCategories(categories) {
  return fetch("/api/set-categories", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ categories }),
  });
}

export function moveFile(filename, target_dir) {
  return fetch("/api/move-file", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ filename, target_dir }),
  });
}

export function deleteImage(filename) {
  return fetch(`/api/image/${filename}`, { method: "DELETE" });
}

export function fetchBackends() {
  return fetch("/api/backends");
}

export function postInfer(body) {
  return fetch("/api/infer", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

export function fetchInferStatus(jobId) {
  return fetch(`/api/infer/status/${jobId}`);
}

export function samStatus(filename) {
  const q = filename ? `?filename=${encodeURIComponent(filename)}` : "";
  return fetch(`/api/sam/status${q}`);
}

export function samEmbed(filename) {
  return fetch("/api/sam/embed", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ filename }),
  });
}

export function samPoint(body) {
  return fetch("/api/sam/point", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}
