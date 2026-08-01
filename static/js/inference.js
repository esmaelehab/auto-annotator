import { S } from "./state.js";
import { setStatus } from "./ui.js";
import { loadImage } from "./directory.js";
import * as api from "./api.js";

export async function startInference() {
  const backend = document.getElementById("backendSelect").value;
  const prompt = document.getElementById("promptInput").value.trim();
  const confThreshold = parseFloat(document.getElementById("confSlider").value);

  const info = S.backends[backend] || {};
  if (!info.available) {
    const why = info.reason || info.error;
    setStatus(`${backend.toUpperCase()} backend is offline!${why ? ` (${why})` : ""}`);
    return;
  }

  if (backend === "vlm" && !prompt) {
    setStatus("Enter a prompt for VLM");
    return;
  }

  // Avoid stacking poll loops if a previous job is still being polled.
  if (S.pollInterval) clearInterval(S.pollInterval);

  document.getElementById("inferBtn").disabled = true;
  setStatus(`Starting ${backend.toUpperCase()} inference...`);

  try {
    const res = await api.postInfer({
      prompt: prompt,
      batch_size: 8,
      backend: backend,
      conf_threshold: confThreshold,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setStatus(`Inference failed: ${err.detail || res.statusText}`);
      document.getElementById("inferBtn").disabled = false;
      return;
    }

    const data = await res.json();
    if (!data.job_id) {
      setStatus("Error: no job_id returned");
      document.getElementById("inferBtn").disabled = false;
      return;
    }
    S.pollInterval = setInterval(() => pollInference(data.job_id, backend), 500);
  } catch (e) {
    setStatus(`Error: ${e.message}`);
    document.getElementById("inferBtn").disabled = false;
  }
}

export async function pollInference(jobId, backend) {
  const res = await api.fetchInferStatus(jobId);
  const job = await res.json();

  const pct = job.total > 0 ? (job.progress / job.total * 100) : 0;
  document.getElementById("progressFill").style.width = pct + "%";
  setStatus(`[${backend.toUpperCase()}] ${job.progress}/${job.total} images processed`);

  if (job.status === "done" || job.status === "error") {
    clearInterval(S.pollInterval);
    S.pollInterval = null;
    document.getElementById("inferBtn").disabled = false;
    document.getElementById("progressFill").style.width = "0%";

    if (job.status === "done") {
      setStatus(`${backend.toUpperCase()} inference complete! ${job.total} images processed.`);
      loadImage(S.currentIndex);
    } else {
      setStatus(`Inference error: ${job.error || "unknown"}`);
    }
  }
}
