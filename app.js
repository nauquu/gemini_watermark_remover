const el = {
  statusDot: document.getElementById("statusDot"),
  statusSpinner: document.getElementById("statusSpinner"),
  statusText: document.getElementById("statusText"),
  btnAddMore: document.getElementById("btnAddMore"),
  fileInput: document.getElementById("fileInput"),
  btnDownloadZip: document.getElementById("btnDownloadZip"),
  btnDownloadOne: document.getElementById("btnDownloadOne"),
  progressTrack: document.getElementById("progressTrack"),
  progressFill: document.getElementById("progressFill"),
  stage: document.getElementById("stage"),
  dropzone: document.getElementById("dropzone"),
  btnPickEmpty: document.getElementById("btnPickEmpty"),
  previewImg: document.getElementById("previewImg"),
  compareWrap: document.getElementById("compareWrap"),
  compareBeforeImg: document.getElementById("compareBeforeImg"),
  compareAfterImg: document.getElementById("compareAfterImg"),
  compareSlider: document.getElementById("compareSlider"),
  filmstrip: document.getElementById("filmstrip"),
};

const worker = new Worker("./worker.js", { type: "module" });

let modelReady = false;
let queue = [];
let selectedId = null;
let activeJobId = null;
let splitPct = 50;
let nextId = 1;

function isValidImageName(name) {
  return /\.(png|jpe?g|webp)$/i.test(name) && !/_sach\.png$/i.test(name);
}

function setStatus(state, text, spinning = false) {
  el.statusDot.className = "status-dot" + (state ? ` ${state}` : "");
  el.statusSpinner.classList.toggle("hidden", !spinning);
  el.statusText.textContent = text;
}

function setProgress(visible, pct = 0) {
  el.progressTrack.classList.toggle("hidden", !visible);
  if (visible) {
    const p = Math.max(0, Math.min(100, Math.round(pct)));
    el.progressFill.style.width = `${p}%`;
    el.progressTrack.setAttribute("aria-valuenow", String(p));
  }
}

function fitCompareWrap(w, h) {
  const nw = w || el.compareBeforeImg.naturalWidth;
  const nh = h || el.compareBeforeImg.naturalHeight;
  if (!nw || !nh) return;
  const sw = Math.max(1, el.stage.clientWidth - 32);
  const sh = Math.max(1, el.stage.clientHeight - 32);
  const scale = Math.min(sw / nw, sh / nh);
  el.compareWrap.style.width = `${Math.max(1, Math.floor(nw * scale))}px`;
  el.compareWrap.style.height = `${Math.max(1, Math.floor(nh * scale))}px`;
}

function syncStatusFromSelection() {
  if (activeJobId !== null) return;
  const sel = queue.find((x) => x.id === selectedId);
  if (!sel) {
    setStatus(modelReady ? "ready" : "", modelReady ? "Sẵn sàng" : "Chưa nạp model", false);
    return;
  }
  if (sel.status === "done") {
    setStatus("ready", `Đã xóa · ${sel.w}×${sel.h} · ${sel.dt}s`, false);
  } else if (sel.status === "skip") {
    setStatus("warn", `Không thấy logo · ${sel.w}×${sel.h}`, false);
  } else if (sel.status === "err") {
    setStatus("error", sel.errMsg || "Lỗi xử lý", false);
  } else {
    setStatus("", `Đang chờ · ${sel.file.name}`, false);
  }
}

function syncControls() {
  const doneCount = queue.filter((x) => x.cleanBlob).length;
  const sel = queue.find((x) => x.id === selectedId);
  const busy = activeJobId !== null;

  el.btnAddMore.classList.toggle("hidden", queue.length === 0);
  el.btnDownloadZip.classList.toggle("hidden", doneCount < 2);
  el.btnDownloadZip.disabled = busy || doneCount < 2;
  el.btnDownloadOne.classList.toggle("hidden", !sel?.cleanBlob);
  el.btnDownloadOne.disabled = !sel?.cleanBlob;
}

function updateStripDot(item) {
  const dot = el.filmstrip.querySelector(`.strip-item[data-id="${item.id}"] .strip-dot`);
  if (!dot) return;
  dot.className = "strip-dot " + (item.status === "done" || item.status === "skip" || item.status === "err" ? item.status : "");
}

function updateStripSelection() {
  for (const card of el.filmstrip.children) {
    const isSel = Number(card.dataset.id) === selectedId;
    card.classList.toggle("selected", isSel);
    const btn = card.querySelector(".strip-select");
    if (btn) btn.setAttribute("aria-pressed", String(isSel));
  }
}

function renderFilmstrip() {
  if (queue.length <= 1) {
    el.filmstrip.classList.add("hidden");
    el.filmstrip.innerHTML = "";
    return;
  }
  el.filmstrip.classList.remove("hidden");
  el.filmstrip.innerHTML = "";

  for (const item of queue) {
    const isSel = item.id === selectedId;
    const card = document.createElement("div");
    card.className = "strip-item" + (isSel ? " selected" : "");
    card.dataset.id = String(item.id);

    const selBtn = document.createElement("button");
    selBtn.className = "strip-select";
    selBtn.type = "button";
    selBtn.setAttribute("aria-pressed", String(isSel));
    selBtn.setAttribute("aria-label", item.file.name);
    selBtn.onclick = () => {
      selectedId = item.id;
      updateStripSelection();
      renderPreview();
      syncControls();
      syncStatusFromSelection();
    };

    const img = document.createElement("img");
    img.className = "strip-thumb";
    img.loading = "lazy";
    img.decoding = "async";
    img.src = item.origUrl;
    img.alt = "";
    selBtn.appendChild(img);

    const dot = document.createElement("span");
    dot.className = "strip-dot " + (item.status === "done" || item.status === "skip" || item.status === "err" ? item.status : "");

    const rm = document.createElement("button");
    rm.className = "strip-remove";
    rm.type = "button";
    rm.setAttribute("aria-label", `Xóa ${item.file.name}`);
    rm.textContent = "✕";
    rm.onclick = () => {
      URL.revokeObjectURL(item.origUrl);
      if (item.cleanUrl) URL.revokeObjectURL(item.cleanUrl);
      queue = queue.filter((x) => x.id !== item.id);
      if (selectedId === item.id) selectedId = queue[0]?.id ?? null;
      renderFilmstrip();
      renderPreview();
      syncControls();
      syncStatusFromSelection();
    };

    card.append(selBtn, dot, rm);
    el.filmstrip.appendChild(card);
  }
}

function renderPreview() {
  const item = queue.find((x) => x.id === selectedId);
  if (!item) {
    el.dropzone.classList.remove("hidden");
    el.previewImg.classList.add("hidden");
    el.compareWrap.classList.add("hidden");
    return;
  }

  el.dropzone.classList.add("hidden");

  if (!item.cleanUrl) {
    el.compareWrap.classList.add("hidden");
    el.previewImg.classList.remove("hidden");
    if (el.previewImg.src !== item.origUrl) el.previewImg.src = item.origUrl;
    return;
  }

  el.previewImg.classList.add("hidden");
  el.compareWrap.classList.remove("hidden");
  if (el.compareBeforeImg.src !== item.origUrl) el.compareBeforeImg.src = item.origUrl;
  if (el.compareAfterImg.src !== item.cleanUrl) el.compareAfterImg.src = item.cleanUrl;
  fitCompareWrap(item.w, item.h);
  el.compareWrap.style.setProperty("--split", `${splitPct}%`);
  el.compareSlider.value = String(splitPct);
}

function pumpWorker() {
  if (activeJobId !== null) return;
  const item = queue.find((x) => x.status === "pending");
  if (!item) {
    el.stage.setAttribute("aria-busy", "false");
    syncControls();
    syncStatusFromSelection();
    if (queue.length > 0) {
      setProgress(true, 100);
      setTimeout(() => {
        if (activeJobId === null) setProgress(false);
      }, 600);
    }
    return;
  }

  activeJobId = item.id;
  item.status = "processing";
  el.stage.setAttribute("aria-busy", "true");
  syncControls();

  const finished = queue.filter((x) => x.status === "done" || x.status === "skip" || x.status === "err").length;
  setStatus("", `Đang xóa ${finished + 1}/${queue.length}...`, true);
  setProgress(true, (finished / queue.length) * 100);

  worker.postMessage({ type: "process", id: item.id, file: item.file });
}

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "status") {
    setStatus(msg.state, msg.text, msg.spinning);
    if (msg.progress !== null) setProgress(true, msg.progress);
    return;
  }
  if (msg.type === "modelReady") {
    modelReady = true;
    if (activeJobId === null) syncStatusFromSelection();
    return;
  }
  if (msg.type === "done" || msg.type === "error") {
    const item = queue.find((x) => x.id === msg.id);
    if (item) {
      if (msg.type === "done") {
        item.w = msg.w;
        item.h = msg.h;
        item.status = msg.status;
        item.dt = msg.dt || "";
        item.cleanBlob = msg.cleanBlob || null;
        item.cleanUrl = msg.cleanBlob ? URL.createObjectURL(msg.cleanBlob) : null;
      } else {
        item.status = "err";
        item.errMsg = msg.message || "Lỗi xử lý";
      }
      updateStripDot(item);
      if (selectedId === item.id) {
        renderPreview();
      }
    }
    activeJobId = null;
    syncControls();
    pumpWorker();
  }
};

worker.onerror = (err) => {
  activeJobId = null;
  el.stage.setAttribute("aria-busy", "false");
  setProgress(false);
  setStatus("error", `Lỗi worker: ${err.message || "Không xác định"}`, false);
  syncControls();
};

function addFiles(fileList) {
  const valid = [...fileList].filter((f) => f && isValidImageName(f.name));
  if (valid.length === 0) return;

  for (const file of valid) {
    const item = {
      id: nextId++,
      file,
      origUrl: URL.createObjectURL(file),
      cleanUrl: null,
      cleanBlob: null,
      w: 0,
      h: 0,
      status: "pending",
      dt: "",
      errMsg: "",
    };
    queue.push(item);
    if (selectedId === null) selectedId = item.id;
  }

  renderFilmstrip();
  renderPreview();
  syncControls();
  pumpWorker();
}

async function readDroppedEntries(dataTransfer) {
  const out = [];
  const entries = [...(dataTransfer.items || [])]
    .map((it) => it.webkitGetAsEntry?.())
    .filter(Boolean);

  if (entries.length === 0) return [...dataTransfer.files];

  setStatus("", "Đang quét thư mục...", true);

  async function walk(entry) {
    if (entry.isFile) {
      if (!isValidImageName(entry.name)) return;
      const f = await new Promise((res) => entry.file(res, () => res(null)));
      if (f) out.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      while (true) {
        const batch = await new Promise((res) => reader.readEntries(res, () => res([])));
        if (!batch.length) break;
        for (const sub of batch) await walk(sub);
      }
    }
  }

  for (const ent of entries) await walk(ent);
  out.sort((a, b) => a.name.localeCompare(b.name));
  return out;
}

// Event bindings
el.fileInput.onchange = (e) => {
  addFiles(e.target.files);
  e.target.value = "";
};

el.btnPickEmpty.onclick = (e) => {
  e.stopPropagation();
  el.fileInput.click();
};
el.dropzone.onclick = () => el.fileInput.click();
el.dropzone.onkeydown = (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
};

window.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.stage.classList.add("dragover");
});
window.addEventListener("dragleave", (e) => {
  if (e.relatedTarget === null) el.stage.classList.remove("dragover");
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  el.stage.classList.remove("dragover");
  const files = await readDroppedEntries(e.dataTransfer);
  addFiles(files);
});

el.compareSlider.oninput = (e) => {
  splitPct = Number(e.target.value);
  el.compareWrap.style.setProperty("--split", `${splitPct}%`);
};
el.compareSlider.ondblclick = () => {
  splitPct = 50;
  el.compareSlider.value = "50";
  el.compareWrap.style.setProperty("--split", "50%");
};

el.compareBeforeImg.onload = () => {
  const sel = queue.find((x) => x.id === selectedId);
  if (sel?.cleanUrl) fitCompareWrap(sel.w, sel.h);
};

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    const sel = queue.find((x) => x.id === selectedId);
    if (sel?.cleanUrl) fitCompareWrap(sel.w, sel.h);
  }).observe(el.stage);
}

window.addEventListener("paste", (e) => {
  const items = [...(e.clipboardData?.items || [])];
  const files = items
    .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
    .map((it) => it.getAsFile())
    .filter(Boolean);
  if (files.length > 0) addFiles(files);
});

el.btnDownloadOne.onclick = () => {
  const sel = queue.find((x) => x.id === selectedId);
  if (!sel?.cleanBlob) return;
  const stem = sel.file.name.replace(/\.[^.]+$/, "");
  const url = URL.createObjectURL(sel.cleanBlob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${stem}_sach.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

el.btnDownloadZip.onclick = async () => {
  const zip = new JSZip();
  for (const item of queue) {
    if (!item.cleanBlob) continue;
    const stem = item.file.name.replace(/\.[^.]+$/, "");
    zip.file(`${stem}_sach.png`, item.cleanBlob);
  }
  const blob = await zip.generateAsync({ type: "blob" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "anh_da_xoa_logo.zip";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

worker.postMessage({ type: "preload" });
