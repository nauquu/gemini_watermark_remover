import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";
import {
  computeCropBox,
  detectWatermarks,
  featherMask512,
  rasterizeMarkMask512,
} from "./detector.js";

const MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx";
const CACHE_NAME = "xoa-logo-gemini-v1";
const ORT_WASM_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let ortSession = null;
let modelLoadPromise = null;

function postStatus(state, text, spinning, progress = null) {
  self.postMessage({ type: "status", state, text, spinning, progress });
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
      postStatus("", "Đang nạp model...", true);
      return new Uint8Array(await hit.arrayBuffer());
    }
  }

  postStatus("", "Đang tải model (~198 MB)...", true, 0);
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
    postStatus("", `Đang tải model ${pct}%`, true, pct);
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

async function ensureModelLoaded() {
  if (ortSession) return ortSession;
  if (modelLoadPromise) return modelLoadPromise;

  modelLoadPromise = (async () => {
    try {
      const bytes = await fetchModelWithCache();
      postStatus("", "Đang khởi tạo AI...", true);
      ortSession = await createOrtSession(bytes);
      self.postMessage({ type: "modelReady" });
      return ortSession;
    } finally {
      modelLoadPromise = null;
    }
  })();

  return modelLoadPromise;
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

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "preload") {
    if (typeof caches !== "undefined") {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(MODEL_URL);
      if (hit) {
        ensureModelLoaded().catch(() => {});
      }
    }
    return;
  }

  if (msg.type === "process") {
    const { id, file } = msg;
    try {
      const sess = await ensureModelLoaded();
      const bmp = await createImageBitmap(file);
      const w = bmp.width;
      const h = bmp.height;
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(bmp, 0, 0);
      bmp.close();

      const imgData = ctx.getImageData(0, 0, w, h);
      const rgba = imgData.data;

      const t0 = performance.now();
      const { sparkles, pill } = detectWatermarks(rgba, w, h);
      const marks = [...sparkles, ...(pill ? [pill] : [])];

      if (marks.length === 0) {
        self.postMessage({ type: "done", id, w, h, status: "skip" });
        return;
      }

      for (const mk of marks) {
        await runLamaPatch(sess, rgba, w, h, mk);
      }

      ctx.putImageData(imgData, 0, 0);
      const cleanBlob = await canvas.convertToBlob({ type: "image/png" });
      const dt = ((performance.now() - t0) / 1000).toFixed(2);
      self.postMessage({ type: "done", id, w, h, status: "done", dt, cleanBlob });
    } catch (err) {
      self.postMessage({ type: "error", id, message: err?.message || String(err) });
    }
  }
};
