/**
 * Pure-JS Gemini sparkle & AI pill detector + 512x512 native mask builder.
 * Works in both Browser ES modules and Node.js without external dependencies.
 */

function astroidTemplate(r, p = 0.74) {
  const side = Math.round(2 * r) + 6;
  const c = (side - 1) / 2;
  const tmpl = new Float32Array(side * side);
  for (let y = 0; y < side; y++) {
    const dy = Math.abs((y - c) / r);
    const dyP = Math.pow(dy, p);
    for (let x = 0; x < side; x++) {
      const dx = Math.abs((x - c) / r);
      const d = Math.pow(dx, p) + dyP;
      const v = (1.0 - d) * 6.0 + 0.5;
      tmpl[y * side + x] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
  }
  return { tmpl, side };
}

function sobel3x3(gray, w, h) {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const a00 = gray[r0 + x - 1], a01 = gray[r0 + x], a02 = gray[r0 + x + 1];
      const a10 = gray[r1 + x - 1],                     a12 = gray[r1 + x + 1];
      const a20 = gray[r2 + x - 1], a21 = gray[r2 + x], a22 = gray[r2 + x + 1];
      gx[r1 + x] = (a02 + 2 * a12 + a22) - (a00 + 2 * a10 + a20);
      gy[r1 + x] = (a20 + 2 * a21 + a22) - (a00 + 2 * a01 + a02);
    }
  }
  return { gx, gy };
}

function buildSparseAstroid(r) {
  const { tmpl, side } = astroidTemplate(r);
  const { gx: tx, gy: ty } = sobel3x3(tmpl, side, side);
  const mid = side >> 1;
  const pts = [];
  const quadTNorm2 = [0, 0, 0, 0];
  let totalTNorm2 = 0;
  for (let y = 1; y < side - 1; y++) {
    for (let x = 1; x < side - 1; x++) {
      const idx = y * side + x;
      const vx = tx[idx];
      const vy = ty[idx];
      const mag2 = vx * vx + vy * vy;
      if (mag2 > 0.01) {
        const q = (y >= mid ? 2 : 0) + (x >= mid ? 1 : 0);
        pts.push(x, y, vx, vy, q);
        quadTNorm2[q] += mag2;
        totalTNorm2 += mag2;
      }
    }
  }
  return { tmpl, side, pts: new Float32Array(pts), quadTNorm2, tNorm: Math.sqrt(totalTNorm2) + 1e-6 };
}

function evalSparseGncc(gx, gy, roiW, x0, y0, sp) {
  const pts = sp.pts;
  let dot = 0;
  let gNorm2 = 0;
  for (let i = 0; i < pts.length; i += 5) {
    const px = x0 + pts[i];
    const py = y0 + pts[i + 1];
    const idx = py * roiW + px;
    const vx = gx[idx];
    const vy = gy[idx];
    dot += vx * pts[i + 2] + vy * pts[i + 3];
    gNorm2 += vx * vx + vy * vy;
  }
  return dot / (Math.sqrt(Math.max(gNorm2, 1e-3)) * sp.tNorm);
}

function evalQuadScores(gx, gy, roiW, x0, y0, sp) {
  const pts = sp.pts;
  const qDot = [0, 0, 0, 0];
  const qGNorm2 = [0, 0, 0, 0];
  for (let i = 0; i < pts.length; i += 5) {
    const idx = (y0 + pts[i + 1]) * roiW + (x0 + pts[i]);
    const vx = gx[idx];
    const vy = gy[idx];
    const q = pts[i + 4] | 0;
    qDot[q] += vx * pts[i + 2] + vy * pts[i + 3];
    qGNorm2[q] += vx * vx + vy * vy;
  }
  const qs = [0, 0, 0, 0];
  for (let q = 0; q < 4; q++) {
    qs[q] = qDot[q] / (Math.sqrt(qGNorm2[q]) * Math.sqrt(sp.quadTNorm2[q]) + 1e-6);
  }
  return qs;
}

function medianOf(arr) {
  if (arr.length === 0) return 0;
  arr.sort((a, b) => a - b);
  const m = arr.length >> 1;
  return (arr.length & 1) ? arr[m] : 0.5 * (arr[m - 1] + arr[m]);
}

function evalSparkleFull(gray, gx, gy, roiW, x0, y0, sp) {
  const qs = evalQuadScores(gx, gy, roiW, x0, y0, sp);
  const qmin = Math.min(qs[0], qs[1], qs[2], qs[3]);
  const qmean = (qs[0] + qs[1] + qs[2] + qs[3]) * 0.25;

  const side = sp.side;
  const tmpl = sp.tmpl;
  let sumG = 0, sumT = 0, sumGG = 0, sumTT = 0, sumGT = 0;
  const n = side * side;
  const coreVals = [];
  const ringVals = [];

  for (let y = 0; y < side; y++) {
    const gRow = (y0 + y) * roiW + x0;
    const tRow = y * side;
    for (let x = 0; x < side; x++) {
      const g = gray[gRow + x];
      const t = tmpl[tRow + x];
      sumG += g;
      sumT += t;
      sumGG += g * g;
      sumTT += t * t;
      sumGT += g * t;
      if (t > 0.8) {
        coreVals.push(g);
      } else if (t < 0.02) {
        // Approximate 7px ring outside star
        const nearStar =
          (x >= 6 && tmpl[tRow + x - 6] > 0.05) ||
          (x + 6 < side && tmpl[tRow + x + 6] > 0.05) ||
          (y >= 6 && tmpl[(y - 6) * side + x] > 0.05) ||
          (y + 6 < side && tmpl[(y + 6) * side + x] > 0.05);
        if (nearStar) ringVals.push(g);
      }
    }
  }
  const num = sumGT - (sumG * sumT) / n;
  const den = Math.sqrt(Math.max(0, sumGG - (sumG * sumG) / n) * Math.max(0, sumTT - (sumT * sumT) / n)) + 1e-6;
  const incc = num / den;
  const margin = medianOf(coreVals) - medianOf(ringVals);
  return { qmin, qmean, incc, margin };
}

function probeExactSlot(gx, gy, roiW, roiH, cxEst, cyEst, rEst) {
  let bestTop2 = -1;
  let bestTop3 = 0;
  let bestCx = cxEst;
  let bestCy = cyEst;
  let bestR = rEst;
  for (const dr of [-2, 0, 2]) {
    const r = Math.max(16, rEst + dr);
    const sp = buildSparseAstroid(r);
    const ts = sp.side;
    for (let dy = -6; dy <= 6; dy += 2) {
      for (let dx = -6; dx <= 6; dx += 2) {
        const x0 = Math.round(cxEst + dx - ts / 2);
        const y0 = Math.round(cyEst + dy - ts / 2);
        if (x0 < 0 || y0 < 0 || x0 + ts > roiW || y0 + ts > roiH) continue;
        const qs = evalQuadScores(gx, gy, roiW, x0, y0, sp).sort((a, b) => b - a);
        const top2 = 0.5 * (qs[0] + qs[1]);
        const top3 = (qs[0] + qs[1] + qs[2]) / 3;
        if (top2 > bestTop2) {
          bestTop2 = top2;
          bestTop3 = top3;
          bestCx = x0 + ts / 2;
          bestCy = y0 + ts / 2;
          bestR = r;
        }
      }
    }
  }
  return { top2: bestTop2, top3: bestTop3, cx: bestCx, cy: bestCy, r: bestR };
}

function downsampleGray(gray, w, h, ds) {
  const dw = Math.floor(w / ds);
  const dh = Math.floor(h / ds);
  const out = new Float32Array(dw * dh);
  const inv = 1 / (ds * ds);
  for (let y = 0; y < dh; y++) {
    const sy0 = y * ds;
    for (let x = 0; x < dw; x++) {
      const sx0 = x * ds;
      let sum = 0;
      for (let dy = 0; dy < ds; dy++) {
        const row = (sy0 + dy) * w + sx0;
        for (let dx = 0; dx < ds; dx++) sum += gray[row + dx];
      }
      out[y * dw + x] = sum * inv;
    }
  }
  return { gray: out, w: dw, h: dh };
}

function isValidSparkle(s) {
  return (
    (s.qmin >= 0.22 && s.qmean >= 0.34 && s.incc >= 0.30 && s.margin >= 10.0) ||
    (s.qmin >= 0.32 && s.qmean >= 0.42)
  );
}

function verifyNativeSparkle(gray, gx, gy, rx, ry, ox, oy, cand, ds) {
  const step = Math.max(2, ds);
  let best = null;
  for (const dr of [-ds, 0, ds]) {
    const r = Math.max(18, Math.round(cand.r + dr));
    const sp = buildSparseAstroid(r);
    const ts = sp.side;
    if (ts >= rx || ts >= ry) continue;
    const baseX = Math.round(cand.cx - ox - ts / 2);
    const baseY = Math.round(cand.cy - oy - ts / 2);
    for (let dy = -ds; dy <= ds; dy += step) {
      const y0 = baseY + dy;
      if (y0 < 0 || y0 + ts > ry) continue;
      for (let dx = -ds; dx <= ds; dx += step) {
        const x0 = baseX + dx;
        if (x0 < 0 || x0 + ts > rx) continue;
        const s = evalSparkleFull(gray, gx, gy, rx, x0, y0, sp);
        const score = s.qmin + s.qmean + Math.max(0, s.incc);
        if (isValidSparkle(s) && (!best || score > best.score)) {
          best = { score, cx: ox + x0 + ts / 2, cy: oy + y0 + ts / 2, r, source: "auto" };
        }
      }
    }
  }
  return best;
}

function scanSparkleRoi(gray, gx, gy, rw, rh, ox, oy, w, h, ds, diagOnly) {
  const mSide = Math.min(w, h);
  const rMin = Math.max(ds > 1 ? 10 : 18, Math.round((mSide * 0.016) / ds));
  const rMax = Math.min(130, Math.round((mSide * 0.055) / ds));
  const step = Math.max(2, Math.floor((rMax - rMin) / 18));

  const cands = [];
  for (let r = rMin; r <= rMax; r += step) {
    const sp = buildSparseAstroid(r);
    const ts = sp.side;
    if (ts >= rh || ts >= rw) continue;
    const maxDiag = Math.max(24, 0.45 * r * ds);
    const stride = Math.max(4, Math.floor(r * 0.14));
    const refWin = Math.max(3, Math.ceil(stride * 0.6));

    const peaks = [];
    for (let y = 0; y <= rh - ts; y += stride) {
      const distB = h - (oy + (y + ts / 2) * ds);
      for (let x = 0; x <= rw - ts; x += stride) {
        if (diagOnly) {
          const distR = w - (ox + (x + ts / 2) * ds);
          if (Math.abs(distR - distB) > maxDiag) continue;
        }
        const g = evalSparseGncc(gx, gy, rw, x, y, sp);
        if (g >= 0.20) {
          peaks.push({ g, x, y });
        }
      }
    }
    peaks.sort((a, b) => b.g - a.g);

    // Refine top 2 separated coarse peaks at stride 1
    const tried = [];
    for (const pk of peaks) {
      if (tried.length >= 2) break;
      if (tried.some((t) => Math.abs(t.x - pk.x) < r && Math.abs(t.y - pk.y) < r)) continue;
      let bestG = -1, bestX = pk.x, bestY = pk.y;
      const yLo = Math.max(0, pk.y - refWin), yHi = Math.min(rh - ts, pk.y + refWin);
      const xLo = Math.max(0, pk.x - refWin), xHi = Math.min(rw - ts, pk.x + refWin);
      for (let y = yLo; y <= yHi; y++) {
        for (let x = xLo; x <= xHi; x++) {
          const g = evalSparseGncc(gx, gy, rw, x, y, sp);
          if (g > bestG) {
            bestG = g;
            bestX = x;
            bestY = y;
          }
        }
      }
      if (bestG >= 0.25) {
        tried.push({ x: bestX, y: bestY });
        const s = evalSparkleFull(gray, gx, gy, rw, bestX, bestY, sp);
        if (isValidSparkle(s)) {
          cands.push({
            score: s.qmin + s.qmean + Math.max(0, s.incc),
            cx: ox + (bestX + ts / 2) * ds,
            cy: oy + (bestY + ts / 2) * ds,
            r: r * ds,
            source: "auto",
          });
        }
      }
    }
  }
  return cands;
}

function detectSparkles(rgba, w, h) {
  const mSide = Math.min(w, h);
  const rx = Math.min(w, Math.max(300, Math.floor(mSide * 0.30)));
  const ry = Math.min(h, Math.max(300, Math.floor(mSide * 0.30)));
  const ox = w - rx;
  const oy = h - ry;

  const gray = new Float32Array(rx * ry);
  for (let y = 0; y < ry; y++) {
    const srcRow = (oy + y) * w + ox;
    const dstRow = y * rx;
    for (let x = 0; x < rx; x++) {
      const idx = (srcRow + x) * 4;
      gray[dstRow + x] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
    }
  }
  const { gx, gy } = sobel3x3(gray, rx, ry);

  let cands = scanSparkleRoi(gray, gx, gy, rx, ry, ox, oy, w, h, 1, true);
  if (cands.length === 0) {
    // Fallback: scan full bottom-right ROI (handles unevenly cropped or off-diagonal logos)
    const ds = Math.max(1, Math.round(Math.max(rx, ry) / 320));
    if (ds === 1) {
      cands = scanSparkleRoi(gray, gx, gy, rx, ry, ox, oy, w, h, 1, false);
    } else {
      const d = downsampleGray(gray, rx, ry, ds);
      const dg = sobel3x3(d.gray, d.w, d.h);
      const dsCands = scanSparkleRoi(d.gray, dg.gx, dg.gy, d.w, d.h, ox, oy, w, h, ds, false);
      for (const c of dsCands) {
        const verified = verifyNativeSparkle(gray, gx, gy, rx, ry, ox, oy, c, ds);
        if (verified) cands.push(verified);
      }
    }
  }

  cands.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const c of cands) {
    if (kept.every((k) => Math.abs(c.cx - k.cx) > Math.max(c.r, k.r) * 0.85 || Math.abs(c.cy - k.cy) > Math.max(c.r, k.r) * 0.85)) {
      kept.push(c);
    }
  }

  // Exact-slot probes (catches low-contrast white-car sparkles)
  const slots = [
    [w - mSide / 6, h - mSide / 6, mSide / 30, 0.215, 0.155],
    [w - mSide * 0.052, h - mSide * 0.052, mSide * 0.022, 0.28, 0.22],
  ];
  for (const [scx, scy, sr, t2Min, t3Min] of slots) {
    if (kept.some((k) => Math.abs(k.cx - scx) < Math.max(k.r, sr) * 0.85 && Math.abs(k.cy - scy) < Math.max(k.r, sr) * 0.85)) {
      continue;
    }
    const res = probeExactSlot(gx, gy, rx, ry, scx - ox, scy - oy, sr);
    if (res.top2 >= t2Min && res.top3 >= t3Min) {
      const sp = buildSparseAstroid(res.r);
      const x0 = Math.round(res.cx - sp.side / 2);
      const y0 = Math.round(res.cy - sp.side / 2);
      if (x0 >= 0 && y0 >= 0 && x0 + sp.side <= rx && y0 + sp.side <= ry) {
        const s = evalSparkleFull(gray, gx, gy, rx, x0, y0, sp);
        if (
          (s.incc >= 0.25 && s.margin >= 3.0 && s.qmean >= 0.22) ||
          (s.qmin >= 0.30 && s.qmean >= 0.40)
        ) {
          kept.push({ cx: ox + res.cx, cy: oy + res.cy, r: res.r, source: "slot" });
        }
      }
    }
  }

  return kept;
}

// 5x7 bitmap glyphs for "A" and "I" so AI pill template works identically in Browser & Node
const GLYPH_A = [
  "01110",
  "10001",
  "10001",
  "11111",
  "10001",
  "10001",
  "10001",
];
const GLYPH_I = [
  "111",
  "010",
  "010",
  "010",
  "010",
  "010",
  "111",
];

function buildAiPillTemplate(hPill) {
  const wPill = Math.round(hPill * 1.42);
  const pad = 4;
  const tw = wPill + 2 * pad;
  const th = hPill + 2 * pad;
  const tmpl = new Float32Array(tw * th);
  const rad = hPill / 2;
  const cy = pad + rad;
  const xLeft = pad + rad;
  const xRight = pad + wPill - rad;

  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) {
      const cx = x < xLeft ? xLeft : x > xRight ? xRight : x;
      const dist = Math.hypot(x - cx, y - cy);
      if (dist <= rad) {
        tmpl[y * tw + x] = 255;
      }
    }
  }

  // Draw "AI" centered inside capsule
  const gh = hPill * 0.48;
  const gwA = gh * 0.68;
  const gwI = gh * 0.36;
  const gap = gh * 0.20;
  const totalW = gwA + gap + gwI;
  const startX = (tw - totalW) / 2;
  const startY = (th - gh) / 2;

  function drawGlyph(glyph, gx0, gw) {
    const rows = glyph.length;
    const cols = glyph[0].length;
    for (let y = Math.floor(startY); y < Math.ceil(startY + gh); y++) {
      const gy = ((y - startY) / gh) * rows;
      const ry = Math.min(rows - 1, Math.max(0, Math.floor(gy)));
      for (let x = Math.floor(gx0); x < Math.ceil(gx0 + gw); x++) {
        const gx = ((x - gx0) / gw) * cols;
        const rx = Math.min(cols - 1, Math.max(0, Math.floor(gx)));
        if (glyph[ry][rx] === "1" && y >= 0 && y < th && x >= 0 && x < tw) {
          tmpl[y * tw + x] = 40;
        }
      }
    }
  }
  drawGlyph(GLYPH_A, startX, gwA);
  drawGlyph(GLYPH_I, startX + gwA + gap, gwI);
  return { tmpl, tw, th };
}

function nccAt(gray, gw, x0, y0, tmpl, tw, th) {
  let sumG = 0, sumT = 0, sumGG = 0, sumTT = 0, sumGT = 0;
  const n = tw * th;
  for (let y = 0; y < th; y++) {
    const gRow = (y0 + y) * gw + x0;
    const tRow = y * tw;
    for (let x = 0; x < tw; x++) {
      const g = gray[gRow + x];
      const t = tmpl[tRow + x];
      sumG += g;
      sumT += t;
      sumGG += g * g;
      sumTT += t * t;
      sumGT += g * t;
    }
  }
  const num = sumGT - (sumG * sumT) / n;
  const den = Math.sqrt(Math.max(0, sumGG - (sumG * sumG) / n) * Math.max(0, sumTT - (sumT * sumT) / n)) + 1e-6;
  return num / den;
}

function detectAiPill(rgba, w, h) {
  const rw = Math.min(w, 160);
  const rh = Math.min(h, 140);
  const ox = w - rw;
  const oy = h - rh;
  const gray = new Float32Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    const srcRow = (oy + y) * w + ox;
    const dstRow = y * rw;
    for (let x = 0; x < rw; x++) {
      const idx = (srcRow + x) * 4;
      gray[dstRow + x] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
    }
  }

  let bestScore = 0;
  let bestBox = null;
  for (let hp = 28; hp <= 54; hp += 4) {
    const { tmpl, tw, th } = buildAiPillTemplate(hp);
    if (th >= rh || tw >= rw) continue;
    let cBest = -1, cX = 0, cY = 0;
    for (let y = 0; y <= rh - th; y += 2) {
      for (let x = 0; x <= rw - tw; x += 2) {
        const s = nccAt(gray, rw, x, y, tmpl, tw, th);
        if (s > cBest) {
          cBest = s;
          cX = x;
          cY = y;
        }
      }
    }
    for (let y = Math.max(0, cY - 2); y <= Math.min(rh - th, cY + 2); y++) {
      for (let x = Math.max(0, cX - 2); x <= Math.min(rw - tw, cX + 2); x++) {
        const s = nccAt(gray, rw, x, y, tmpl, tw, th);
        if (s > bestScore) {
          bestScore = s;
          bestBox = { x: ox + x, y: oy + y, w: tw, h: th, score: s };
        }
      }
    }
  }
  return bestScore >= 0.58 ? bestBox : null;
}

export function detectWatermarks(rgba, w, h, options = {}) {
  const sparkles = detectSparkles(rgba, w, h);
  let pill = detectAiPill(rgba, w, h);

  if (options.forceLarge) {
    const mSide = Math.min(w, h);
    const cxL = w - mSide / 6;
    const cyL = h - mSide / 6;
    const rL = mSide / 30;
    if (!sparkles.some((s) => Math.abs(s.cx - cxL) < rL && Math.abs(s.cy - cyL) < rL)) {
      sparkles.push({ cx: cxL, cy: cyL, r: rL, source: "force" });
    }
  }
  if (options.forceAi && !pill) {
    pill = { x: w - 94, y: h - 76, w: 68, h: 52, score: 1.0 };
  }
  return { sparkles, pill };
}

export function computeCropBox(w, h, mark) {
  const mcx = mark.cx !== undefined ? mark.cx : mark.x + mark.w / 2;
  const mcy = mark.cy !== undefined ? mark.cy : mark.y + mark.h / 2;
  if (w < 512 || h < 512) {
    return { x: 0, y: 0, cw: Math.min(w, 512), ch: Math.min(h, 512), padded: true };
  }
  const x = Math.max(0, Math.min(w - 512, Math.floor(mcx) - 256));
  const y = Math.max(0, Math.min(h - 512, Math.floor(mcy) - 256));
  return { x, y, cw: 512, ch: 512, padded: false };
}

export function rasterizeMarkMask512(mark, cropX, cropY) {
  const mask = new Float32Array(512 * 512);
  if (mark.r !== undefined) {
    const r = mark.r * 1.03;
    const k = Math.max(11, Math.round(mark.r * 0.24)) | 1;
    const dilR = (k - 1) / 2;
    const dilR2 = dilR * dilR;
    const lcx = mark.cx - cropX;
    const lcy = mark.cy - cropY;

    // Raw astroid mask inside 512x512
    const raw = new Uint8Array(512 * 512);
    const y0 = Math.max(0, Math.floor(lcy - r - 2));
    const y1 = Math.min(511, Math.ceil(lcy + r + 2));
    const x0 = Math.max(0, Math.floor(lcx - r - 2));
    const x1 = Math.min(511, Math.ceil(lcx + r + 2));
    for (let y = y0; y <= y1; y++) {
      const dyP = Math.pow(Math.abs((y - lcy) / r), 0.74);
      for (let x = x0; x <= x1; x++) {
        if (Math.pow(Math.abs((x - lcx) / r), 0.74) + dyP <= 1.0) {
          raw[y * 512 + x] = 1;
        }
      }
    }
    // Elliptical dilation
    const dy0 = Math.max(0, y0 - dilR), dy1 = Math.min(511, y1 + dilR);
    const dx0 = Math.max(0, x0 - dilR), dx1 = Math.min(511, x1 + dilR);
    for (let y = dy0; y <= dy1; y++) {
      for (let x = dx0; x <= dx1; x++) {
        if (raw[y * 512 + x]) {
          mask[y * 512 + x] = 1;
          continue;
        }
        let hit = false;
        const oy0 = Math.max(y0, y - dilR), oy1 = Math.min(y1, y + dilR);
        const ox0 = Math.max(x0, x - dilR), ox1 = Math.min(x1, x + dilR);
        for (let yy = oy0; yy <= oy1 && !hit; yy++) {
          const dyy = (yy - y) * (yy - y);
          for (let xx = ox0; xx <= ox1; xx++) {
            if (raw[yy * 512 + xx] && dyy + (xx - x) * (xx - x) <= dilR2) {
              hit = true;
              break;
            }
          }
        }
        if (hit) mask[y * 512 + x] = 1;
      }
    }
  } else {
    const x1 = Math.max(0, Math.floor(mark.x - 6 - cropX));
    const y1 = Math.max(0, Math.floor(mark.y - 6 - cropY));
    const x2 = Math.min(512, Math.ceil(mark.x + mark.w + 6 - cropX));
    const y2 = Math.min(512, Math.ceil(mark.y + mark.h + 6 - cropY));
    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) {
        mask[y * 512 + x] = 1;
      }
    }
  }
  return mask;
}

export function featherMask512(mask) {
  // Separable Gaussian blur sigma = 2.0 (radius 6), then max(blur, mask)
  const kernel = [];
  const rad = 6;
  const sigma = 2.0;
  let kSum = 0;
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel.push(v);
    kSum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(512 * 512);
  for (let y = 0; y < 512; y++) {
    const row = y * 512;
    for (let x = 0; x < 512; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        const xx = x + i < 0 ? 0 : x + i > 511 ? 511 : x + i;
        acc += mask[row + xx] * kernel[i + rad];
      }
      tmp[row + x] = acc;
    }
  }
  const out = new Float32Array(512 * 512);
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        const yy = y + i < 0 ? 0 : y + i > 511 ? 511 : y + i;
        acc += tmp[yy * 512 + x] * kernel[i + rad];
      }
      const idx = y * 512 + x;
      out[idx] = acc > mask[idx] ? acc : mask[idx];
    }
  }
  return out;
}
