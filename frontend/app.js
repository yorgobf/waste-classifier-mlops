// Static client for the waste classifier API. No build step.
// Talks to the backend ONLY over HTTP: POST /predict (image upload) and GET /model-info.
// API_BASE is empty when the backend serves this page; set it if the frontend is hosted elsewhere.
const API_BASE = "";

const BIN_TEXT = {
  recycling: "Recycling",
  compost: "Compost",
  landfill: "Landfill",
};

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const drop = $("drop");

function percent(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function setStatus(text, { error = false, loading = false } = {}) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
  $("status").classList.toggle("loading", loading);
}

async function loadModelInfo(attempt = 0) {
  try {
    const r = await fetch(`${API_BASE}/model-info`);
    if (r.ok) {
      const info = await r.json();
      $("model-version").textContent = info.version === "local"
        ? "Model: local test model"
        : `Model v${info.version}`;
      return;
    }
  } catch (e) {
    // network error: retry below
  }
  // 503 while the model is still loading: try again for up to a minute.
  if (attempt < 30) setTimeout(() => loadModelInfo(attempt + 1), 2000);
  else $("model-version").textContent = "Model unavailable";
}

function showPreview(file) {
  const img = $("preview");
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  img.hidden = false;
  drop.classList.add("has-image");
  $("drop-text").textContent = "Choose another photo";
}

function render(result) {
  $("label").textContent = result.label;
  const bin = $("bin");
  bin.textContent = BIN_TEXT[result.bin] ?? result.bin;
  bin.className = "bin";
  $("result").dataset.bin = result.bin;
  $("bar-fill").style.width = percent(result.confidence);
  $("confidence").textContent = `${percent(result.confidence)} confident`;

  const list = $("top3");
  list.replaceChildren(
    ...result.top3.map((t) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = t.label;
      const mini = document.createElement("div");
      mini.className = "mini";
      const fill = document.createElement("div");
      fill.style.width = percent(t.confidence);
      mini.append(fill);
      const value = document.createElement("span");
      value.className = "value";
      value.textContent = percent(t.confidence);
      li.append(name, mini, value);
      return li;
    }),
  );
  $("result").hidden = false;
}

async function classify(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("That file is not an image.", { error: true });
    return;
  }
  showPreview(file);
  setStatus("Classifying…", { loading: true });
  drop.classList.add("busy");

  const body = new FormData();
  body.append("file", file);
  try {
    const r = await fetch(`${API_BASE}/predict`, { method: "POST", body });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const msg = r.status === 503
        ? "The model is still loading. Try again in a moment."
        : data.detail || `Request failed (${r.status}).`;
      setStatus(msg, { error: true });
      $("result").hidden = true;
      return;
    }
    render(data);
    setStatus("");
  } catch (e) {
    setStatus("Could not reach the server.", { error: true });
  } finally {
    drop.classList.remove("busy");
  }
}

fileInput.addEventListener("change", () => classify(fileInput.files[0]));

for (const type of ["dragenter", "dragover"]) {
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.add("dragging");
  });
}
for (const type of ["dragleave", "drop"]) {
  drop.addEventListener(type, () => drop.classList.remove("dragging"));
}
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  classify(e.dataTransfer.files[0]);
});

loadModelInfo();
