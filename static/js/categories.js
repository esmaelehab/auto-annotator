import { S } from "./state.js";
import { setStatus } from "./ui.js";
import { render } from "./render.js";
import { updateBboxList } from "./annotations.js";
import * as api from "./api.js";

export function updateClassSelector() {
  const select = document.getElementById("classSelect");
  select.innerHTML = "";
  if (S.categories.length === 0) {
    select.innerHTML = '<option value="0">class_0</option>';
    return;
  }
  S.categories.forEach((cat) => {
    const opt = document.createElement("option");
    opt.value = cat.id;
    opt.textContent = cat.name;
    select.appendChild(opt);
  });
}

export function getSelectedClass() {
  const select = document.getElementById("classSelect");
  const classId = parseInt(select.value);
  const cat = S.categories.find((c) => c.id === classId);
  return { class_id: classId, label: cat ? cat.name : `class_${classId}` };
}

export function getCategoryName(classId) {
  const cat = S.categories.find((c) => c.id === classId);
  return cat ? cat.name : `class_${classId}`;
}

export function showClassModal() {
  const textarea = document.getElementById("classModalText");
  if (S.categories.length > 0) {
    const maxId = Math.max(...S.categories.map((c) => c.id));
    const lines = [];
    const idMap = {};
    S.categories.forEach((c) => (idMap[c.id] = c.name));
    for (let i = 0; i <= maxId; i++) {
      lines.push(idMap[i] || `class_${i}`);
    }
    textarea.value = lines.join("\n");
  } else {
    textarea.value = "";
  }
  document.getElementById("classModal").classList.add("active");
  textarea.focus();
}

export function hideClassModal() {
  document.getElementById("classModal").classList.remove("active");
}

export async function saveClasses() {
  const text = document.getElementById("classModalText").value.trim();
  if (!text) {
    setStatus("Enter at least one class name");
    return;
  }

  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l);
  const newCategories = lines.map((name, i) => ({ id: i, name: name }));

  try {
    const res = await api.setCategories(newCategories);
    if (res.ok) {
      S.categories = newCategories;
      updateClassSelector();
      hideClassModal();
      setStatus(`Saved ${S.categories.length} classes`);
      render();
      updateBboxList();
    } else {
      setStatus("Failed to save classes");
    }
  } catch (e) {
    setStatus(`Error saving classes: ${e.message}`);
  }
}
