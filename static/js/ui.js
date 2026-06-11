import { S } from "./state.js";
import { updateBboxList } from "./annotations.js";

export function setStatus(msg) {
  document.getElementById("status").textContent = msg;
}

export function updateUI() {
  const filename = S.images[S.currentIndex] || "";
  document.getElementById("imageIndex").value = S.images.length > 0 ? S.currentIndex + 1 : 0;
  document.getElementById("navTotal").textContent = `/ ${S.images.length}`;
  document.getElementById("filename").textContent = filename;

  const count = (S.annotations[filename] || []).length;
  const badge = document.getElementById("annCountBadge");
  if (count > 0) {
    badge.textContent = `${count} bbox${count > 1 ? "es" : ""}`;
    badge.style.background = "#00b894";
    badge.style.color = "#fff";
  } else {
    badge.textContent = "no annotations";
    badge.style.background = "#333";
    badge.style.color = "#aaa";
  }

  updateBboxList();
}
