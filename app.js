import {
  computeCropBox,
  detectWatermarks,
  featherMask512,
  rasterizeMarkMask512,
} from "./detector.js";

const MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx";
const CACHE_NAME = "xoa-logo-gemini-v1";
const ORT_WASM_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const el = {
  statusDot: document.getElementById("statusDot"),
  statusSpinner: document.getElementById("statusSpinner"),
  statusText: document.getElementById("statusText"),
  btnAddMore: document.getElementById("btnAddMore"),
  fileInput: document.getElementById("fileInput"),
  optionsMenu: document.getElementById("optionsMenu"),
  folderInput: document.getElementById("folderInput"),
  modelFileInput: document.getElementById("modelFileInput"),
  optForceLarge: document.getElementById("optForceLarge"),
  optForceAi: document.getElementById("optForceAi"),
  btnRerun: document.getElementById("btnRerun"),
  btnClear: document.getElementById("btnClear"),
  btnDownloadZip: document.getElementById("btnDownloadZip"),
  btnDownloadOne: document.getElementById("btnDownloadOne"),
  progressTrack: document.getElementById("progressTrack"),
  progressFill: document.getElementById("progressFill"),
  stage: document.getElementById("stage"),
  dropzone: document.getElementById("dropzone"),
  btnPickEmpty: document.getElementById("btnPickEmpty"),
  btnPickFolderEmpty: document.getElementById("btnPickFolderEmpty"),
  previewCanvas: document.getElementById("previewCanvas"),
  compareWrap: document.getElementById("compareWrap"),
  compareBeforeCanvas: document.getElementById("compareBeforeCanvas"),
  compareAfterCanvas: document.getElementById("compareAfterCanvas"),
  compareSlider: document.getElementById("compareSlider"),
  modeBar: document.getElementById("modeBar"),
  btnModeDiff: document.getElementById("btnModeDiff"),
  btnModeZoom: document.getElementById("btnModeZoom"),
  btnModeClean: document.getElementById("btnModeClean"),
  filmstrip: document.getElementById("filmstrip"),
};

let ortSession = null;
let modelLoadPromise = null;
let queue = [];
let selectedId = null;
let viewMode = "diff"; // "diff" | "zoom" | "clean"
let splitPct = 50;
let isRunning = false;
let rerunPending = false;
let nextId = 1;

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

async function createOrtSession(modelBytes) {
  ort.env.wasm.wasmPaths = ORT_WASM_BASE;
  ort.env.wasm.numThreads = 1;
  return ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
}

async function fetchModelWithCache() {
  if (typeof caches !== "undefined") {
    const cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(MODEL_URL);
    if (hit) {
      setStatus("", "Đang nạp model...", true);
      return new Uint8Array(await hit.arrayBuffer());
    }
  }

  setStatus("", "Đang tải model (~198 MB)...", true);
  setProgress(true, 0);
  const resp = await fetch(MODEL_URL);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

  const total = Number(resp.headers.get("content-length") || 208044816);
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const pct = Math.min(100, Math.round((received / total) * 100));
    setStatus("", `Đang tải model ${pct}%`, true);
    setProgress(true, pct);
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(MODEL_URL, new Response(merged, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_) {
      // Ignore quota errors
    }
  }
  return merged;
}

async function ensureModelLoaded(localFile = null) {
  if (ortSession && !localFile) return ortSession;
  if (modelLoadPromise && !localFile) return modelLoadPromise;

  const task = (async () => {
    try {
      let bytes;
      if (localFile) {
        setStatus("", `Đang nạp ${localFile.name}...`, true);
        bytes = new Uint8Array(await localFile.arrayBuffer());
      } else {
        bytes = await fetchModelWithCache();
      }
      setStatus("", "Đang khởi tạo AI...", true);
      ortSession = await createOrtSession(bytes);
      setProgress(false);
      setStatus("ready", "Sẵn sàng", false);
      return ortSession;
    } catch (err) {
      setProgress(false);
      setStatus("error", `Lỗi model: ${err.message}`, false);
      throw err;
    } finally {
      modelLoadPromise = null;
    }
  })();

  if (!localFile) modelLoadPromise = task;
  return task;
}

async function decodeImageFile(file) {
  const bmp = await createImageBitmap(file);
  const w = bmp.width;
  const h = bmp.height;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const imgData = ctx.getImageData(0, 0, w, h);
  return { w, h, origRgba: new Uint8ClampedArray(imgData.data) };
}

async function runLamaPatch(sess, rgba, w, h, mark) {
  const { x: cropX, y: cropY, cw, ch, padded } = computeCropBox(w, h, mark);
  const mask512 = rasterizeMarkMask512(mark, cropX, cropY);
  const feather = featherMask512(mask512);

  const patchRgb = new Uint8ClampedArray(512 * 512 * 3);
  for (let py = 0; py < 512; py++) {
    let sy = cropY + py;
    if (padded && sy >= h) sy = Math.max(0, 2 * h - sy - 2);
    for (let px = 0; px < 512; px++) {
      let sx = cropX + px;
      if (padded && sx >= w) sx = Math.max(0, 2 * w - sx - 2);
      const sIdx = (sy * w + sx) * 4;
      const dIdx = (py * 512 + px) * 3;
      patchRgb[dIdx] = rgba[sIdx];
      patchRgb[dIdx + 1] = rgba[sIdx + 1];
      patchRgb[dIdx + 2] = rgba[sIdx + 2];
    }
  }

  const hw = 512 * 512;
  const imgData = new Float32Array(3 * hw);
  const maskData = new Float32Array(hw);
  for (let i = 0; i < hw; i++) {
    const p = i * 3;
    imgData[i] = patchRgb[p] / 255.0;
    imgData[hw + i] = patchRgb[p + 1] / 255.0;
    imgData[2 * hw + i] = patchRgb[p + 2] / 255.0;
    maskData[i] = mask512[i] > 0.5 ? 1.0 : 0.0;
  }

  const imgTensor = new ort.Tensor("float32", imgData, [1, 3, 512, 512]);
  const maskTensor = new ort.Tensor("float32", maskData, [1, 1, 512, 512]);
  const outputs = await sess.run({ image: imgTensor, mask: maskTensor });
  const outArr = outputs.output.data;

  let maxVal = 0;
  for (let i = 0; i < outArr.length; i++) {
    if (outArr[i] > maxVal) maxVal = outArr[i];
  }
  const scale = maxVal <= 1.5 ? 255.0 : 1.0;

  for (let py = 0; py < ch; py++) {
    for (let px = 0; px < cw; px++) {
      const i = py * 512 + px;
      const f = feather[i];
      if (f <= 0.001) continue;
      const p = i * 3;
      const rOut = Math.min(255, Math.max(0, outArr[i] * scale));
      const gOut = Math.min(255, Math.max(0, outArr[hw + i] * scale));
      const bOut = Math.min(255, Math.max(0, outArr[2 * hw + i] * scale));

      const dstIdx = ((cropY + py) * w + (cropX + px)) * 4;
      rgba[dstIdx] = Math.round(rOut * f + patchRgb[p] * (1 - f));
      rgba[dstIdx + 1] = Math.round(gOut * f + patchRgb[p + 1] * (1 - f));
      rgba[dstIdx + 2] = Math.round(bOut * f + patchRgb[p + 2] * (1 - f));
    }
  }
}

async function rgbaToPngBlob(rgba, w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
}

function getZoomRect(item) {
  const { w, h, marks } = item;
  const z = Math.min(w, h, 460);
  if (marks && marks.length > 0) {
    const m = marks[0];
    const cx = m.cx ?? (m.x + m.w / 2);
    const cy = m.cy ?? (m.y + m.h / 2);
    const sx = Math.max(0, Math.min(w - z, Math.round(cx - z / 2)));
    const sy = Math.max(0, Math.min(h - z, Math.round(cy - z / 2)));
    return { sx, sy, z };
  }
  return { sx: w - z, sy: h - z, z };
}

function fitCompareWrap(w, h) {
  const sw = Math.max(1, el.stage.clientWidth - 32);
  const sh = Math.max(1, el.stage.clientHeight - 72);
  if (!w || !h) return;
  const scale = Math.min(sw / w, sh / h);
  el.compareWrap.style.width = `${Math.max(1, Math.floor(w * scale))}px`;
  el.compareWrap.style.height = `${Math.max(1, Math.floor(h * scale))}px`;
}

function drawCropToCanvas(canvas, rgba, w, h, sx, sy, cw, ch) {
  const tmp = document.createElement("canvas");
  tmp.width = w;
  tmp.height = h;
  tmp.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  canvas.width = cw;
  canvas.height = ch;
  canvas.getContext("2d").drawImage(tmp, sx, sy, cw, ch, 0, 0, cw, ch);
}

function syncStatusFromSelection() {
  if (isRunning) return;
  const sel = queue.find((x) => x.id === selectedId);
  if (!sel) {
    setStatus(ortSession ? "ready" : "", ortSession ? "Sẵn sàng" : "Chưa nạp model", false);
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
  const hasItems = queue.length > 0;
  const doneCount = queue.filter((x) => x.cleanBlob).length;
  const sel = queue.find((x) => x.id === selectedId);

  el.btnAddMore.classList.toggle("hidden", !hasItems);
  el.btnRerun.disabled = isRunning || !hasItems;
  el.btnClear.disabled = isRunning || !hasItems;
  el.btnDownloadZip.classList.toggle("hidden", doneCount < 2);
  el.btnDownloadZip.disabled = isRunning || doneCount < 2;
  el.btnDownloadOne.classList.toggle("hidden", !sel?.cleanBlob);
  el.btnDownloadOne.disabled = !sel?.cleanBlob;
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

    const selBtn = document.createElement("button");
    selBtn.className = "strip-select";
    selBtn.type = "button";
    selBtn.setAttribute("aria-pressed", String(isSel));
    selBtn.setAttribute("aria-label", item.file.name);
    selBtn.onclick = () => {
      selectedId = item.id;
      renderFilmstrip();
      renderPreview();
      syncControls();
      syncStatusFromSelection();
    };

    const img = document.createElement("img");
    img.className = "strip-thumb";
    img.src = item.thumbUrl;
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
      if (item.thumbUrl) URL.revokeObjectURL(item.thumbUrl);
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
    el.previewCanvas.classList.add("hidden");
    el.compareWrap.classList.add("hidden");
    el.modeBar.classList.add("hidden");
    return;
  }

  el.dropzone.classList.add("hidden");
  if (!item.origRgba) {
    el.previewCanvas.classList.add("hidden");
    el.compareWrap.classList.add("hidden");
    el.modeBar.classList.add("hidden");
    return;
  }

  const { w, h, origRgba, cleanRgba } = item;
  if (!cleanRgba) {
    el.compareWrap.classList.add("hidden");
    el.modeBar.classList.add("hidden");
    el.previewCanvas.classList.remove("hidden");
    el.previewCanvas.width = w;
    el.previewCanvas.height = h;
    el.previewCanvas.getContext("2d").putImageData(new ImageData(origRgba, w, h), 0, 0);
    return;
  }

  el.modeBar.classList.remove("hidden");
  const btns = [
    [el.btnModeDiff, "diff"],
    [el.btnModeZoom, "zoom"],
    [el.btnModeClean, "clean"],
  ];
  for (const [btn, key] of btns) {
    const active = viewMode === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }

  if (viewMode === "clean") {
    el.compareWrap.classList.add("hidden");
    el.previewCanvas.classList.remove("hidden");
    el.previewCanvas.width = w;
    el.previewCanvas.height = h;
    el.previewCanvas.getContext("2d").putImageData(new ImageData(cleanRgba, w, h), 0, 0);
    return;
  }

  el.previewCanvas.classList.add("hidden");
  el.compareWrap.classList.remove("hidden");

  if (viewMode === "zoom") {
    const { sx, sy, z } = getZoomRect(item);
    drawCropToCanvas(el.compareBeforeCanvas, origRgba, w, h, sx, sy, z, z);
    drawCropToCanvas(el.compareAfterCanvas, cleanRgba, w, h, sx, sy, z, z);
    fitCompareWrap(z, z);
  } else {
    el.compareBeforeCanvas.width = w;
    el.compareBeforeCanvas.height = h;
    el.compareBeforeCanvas.getContext("2d").putImageData(new ImageData(origRgba, w, h), 0, 0);
    el.compareAfterCanvas.width = w;
    el.compareAfterCanvas.height = h;
    el.compareAfterCanvas.getContext("2d").putImageData(new ImageData(cleanRgba, w, h), 0, 0);
    fitCompareWrap(w, h);
  }

  el.compareWrap.style.setProperty("--split", `${splitPct}%`);
  el.compareSlider.value = String(splitPct);
}

async function processQueue(forceAll = false) {
  if (isRunning) {
    rerunPending = true;
    return;
  }
  if (queue.length === 0) return;

  isRunning = true;
  el.stage.setAttribute("aria-busy", "true");
  syncControls();

  try {
    if (forceAll) {
      for (const it of queue) {
        it.status = "pending";
        it.cleanRgba = null;
        it.cleanBlob = null;
        it.marks = null;
      }
      renderFilmstrip();
      renderPreview();
    }

    const sess = await ensureModelLoaded();
    const opts = {
      forceLarge: el.optForceLarge.checked,
      forceAi: el.optForceAi.checked,
    };

    while (true) {
      const idx = queue.findIndex((x) => x.status === "pending");
      if (idx === -1) break;
      const item = queue[idx];
      item.status = "processing";

      if (!item.origRgba) {
        const dec = await decodeImageFile(item.file);
        item.w = dec.w;
        item.h = dec.h;
        item.origRgba = dec.origRgba;
        if (selectedId === item.id) renderPreview();
      }

      const doneOrSkip = queue.filter((x) => x.status === "done" || x.status === "skip").length;
      setStatus("", `Đang xóa ${doneOrSkip + 1}/${queue.length}...`, true);
      setProgress(true, (doneOrSkip / queue.length) * 100);

      const t0 = performance.now();
      const { sparkles, pill } = detectWatermarks(item.origRgba, item.w, item.h, opts);
      const marks = [...sparkles, ...(pill ? [pill] : [])];

      if (marks.length === 0) {
        item.status = "skip";
        item.marks = [];
      } else {
        const workRgba = new Uint8ClampedArray(item.origRgba);
        for (const mk of marks) {
          await runLamaPatch(sess, workRgba, item.w, item.h, mk);
        }
        item.marks = marks;
        item.cleanRgba = workRgba;
        item.cleanBlob = await rgbaToPngBlob(workRgba, item.w, item.h);
        item.dt = ((performance.now() - t0) / 1000).toFixed(2);
        item.status = "done";
      }

      if (selectedId === item.id) {
        if (item.status === "done") viewMode = "diff";
        renderPreview();
        syncStatusFromSelection();
      }
      renderFilmstrip();
      syncControls();
    }

    setProgress(true, 100);
    setTimeout(() => setProgress(false), 600);
  } catch (err) {
    setProgress(false);
    setStatus("error", `Lỗi: ${err.message}`, false);
  } finally {
    isRunning = false;
    el.stage.setAttribute("aria-busy", "false");
    syncControls();
    syncStatusFromSelection();
    if (rerunPending) {
      rerunPending = false;
      processQueue(false);
    }
  }
}

async function addFiles(fileList) {
  const valid = [...fileList].filter((f) => /\.(png|jpe?g|webp)$/i.test(f.name) && !/_sach\.png$/i.test(f.name));
  if (valid.length === 0) return;

  for (const file of valid) {
    const item = {
      id: nextId++,
      file,
      thumbUrl: URL.createObjectURL(file),
      w: 0,
      h: 0,
      origRgba: null,
      cleanRgba: null,
      cleanBlob: null,
      marks: null,
      status: "pending",
      dt: "",
      errMsg: "",
    };
    queue.push(item);
    selectedId = item.id;
    decodeImageFile(file).then(({ w, h, origRgba }) => {
      item.w = w;
      item.h = h;
      item.origRgba = origRgba;
      if (selectedId === item.id) renderPreview();
    });
  }

  renderFilmstrip();
  renderPreview();
  syncControls();
  processQueue(false);
}

async function readDroppedEntries(dataTransfer) {
  const out = [];
  const entries = [...(dataTransfer.items || [])]
    .map((it) => it.webkitGetAsEntry?.())
    .filter(Boolean);

  async function walk(entry) {
    if (entry.isFile) {
      const f = await new Promise((res) => entry.file(res));
      out.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      while (true) {
        const batch = await new Promise((res) => reader.readEntries(res));
        if (!batch.length) break;
        for (const sub of batch) await walk(sub);
      }
    }
  }

  if (entries.length > 0) {
    for (const ent of entries) await walk(ent);
    return out;
  }
  return [...dataTransfer.files];
}

// Event bindings
el.fileInput.onchange = (e) => {
  addFiles(e.target.files);
  e.target.value = "";
};
el.folderInput.onchange = (e) => {
  addFiles(e.target.files);
  el.optionsMenu.open = false;
  e.target.value = "";
};
el.modelFileInput.onchange = async (e) => {
  const f = e.target.files?.[0];
  el.optionsMenu.open = false;
  e.target.value = "";
  if (f) await ensureModelLoaded(f);
};

el.btnPickEmpty.onclick = (e) => {
  e.stopPropagation();
  el.fileInput.click();
};
el.btnPickFolderEmpty.onclick = (e) => {
  e.stopPropagation();
  el.folderInput.click();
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

el.btnRerun.onclick = () => {
  el.optionsMenu.open = false;
  processQueue(true);
};

el.btnClear.onclick = () => {
  for (const item of queue) {
    if (item.thumbUrl) URL.revokeObjectURL(item.thumbUrl);
  }
  queue = [];
  selectedId = null;
  el.optionsMenu.open = false;
  renderFilmstrip();
  renderPreview();
  syncControls();
  syncStatusFromSelection();
};

el.btnModeDiff.onclick = () => { viewMode = "diff"; renderPreview(); };
el.btnModeZoom.onclick = () => { viewMode = "zoom"; renderPreview(); };
el.btnModeClean.onclick = () => { viewMode = "clean"; renderPreview(); };

el.compareSlider.oninput = (e) => {
  splitPct = Number(e.target.value);
  el.compareWrap.style.setProperty("--split", `${splitPct}%`);
};
el.compareSlider.ondblclick = () => {
  splitPct = 50;
  el.compareSlider.value = "50";
  el.compareWrap.style.setProperty("--split", "50%");
};

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    const sel = queue.find((x) => x.id === selectedId);
    if (!sel?.cleanRgba) return;
    if (viewMode === "diff") fitCompareWrap(sel.w, sel.h);
    else if (viewMode === "zoom") {
      const { z } = getZoomRect(sel);
      fitCompareWrap(z, z);
    }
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

window.addEventListener("click", (e) => {
  if (el.optionsMenu.open && !el.optionsMenu.contains(e.target)) {
    el.optionsMenu.open = false;
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && el.optionsMenu.open) {
    el.optionsMenu.open = false;
    return;
  }
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  const map = { "1": el.btnModeDiff, "2": el.btnModeZoom, "3": el.btnModeClean };
  const btn = map[e.key];
  if (btn && !el.modeBar.classList.contains("hidden")) btn.click();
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

// Auto-load from browser Cache Storage on startup if already cached
(async () => {
  if (typeof caches === "undefined") return;
  const cache = await caches.open(CACHE_NAME);
  const hit = await cache.match(MODEL_URL);
  if (hit) {
    ensureModelLoaded();
  }
})();
