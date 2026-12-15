"""Xóa logo Gemini hoàn toàn tự động mọi kích thước ảnh, chạy offline.
Cài:   pip install torch numpy pillow opencv-python
Mô hình (tải 1 lần, đặt cạnh file này):
  https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
Dùng:  python xoa_logo.py anh.png            (hoặc đưa vào nhiều file / cả thư mục)
Tùy chọn:
  -o, --output-dir DIR   Thư mục xuất ảnh (mặc định lưu cạnh file gốc *_sach.png)
  --sao-nho / --sao-lon / --nhan-ai   Tùy chọn ép xóa thủ công (thường không cần dùng)
"""
import argparse
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image


def sao(m, cx, cy, r, p=0.74, dilate_px=None):
    y, x = np.mgrid[: m.shape[0], : m.shape[1]]
    s = ((np.abs((x - cx) / r) ** p + np.abs((y - cy) / r) ** p) <= 1).astype(np.uint8) * 255
    k = dilate_px if dilate_px is not None else (max(11, int(round(r * 0.24))) | 1)
    m |= cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _astroid_tmpl(r, p=0.74):
    side = int(round(2 * r)) + 6
    c = (side - 1) / 2.0
    y, x = np.mgrid[:side, :side]
    d = np.abs((x - c) / r) ** p + np.abs((y - c) / r) ** p
    return np.clip((1.0 - d) * 6.0 + 0.5, 0.0, 1.0).astype(np.float32)


def _quad_scores(gx, gy, tmpl, x0, y0):
    ts = tmpl.shape[0]
    tx = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3)
    ty = cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3)
    pgx, pgy = gx[y0 : y0 + ts, x0 : x0 + ts], gy[y0 : y0 + ts, x0 : x0 + ts]
    mid = ts // 2
    qs = []
    for sy, sx in (
        (slice(0, mid), slice(0, mid)),
        (slice(0, mid), slice(mid, ts)),
        (slice(mid, ts), slice(0, mid)),
        (slice(mid, ts), slice(mid, ts)),
    ):
        qtx, qty = tx[sy, sx], ty[sy, sx]
        qgx, qgy = pgx[sy, sx], pgy[sy, sx]
        mask = (qtx * qtx + qty * qty) > 0.01
        dot = float((qgx[mask] * qtx[mask] + qgy[mask] * qty[mask]).sum())
        den = float(np.sqrt((qgx[mask] ** 2 + qgy[mask] ** 2).sum()) * np.sqrt((qtx[mask] ** 2 + qty[mask] ** 2).sum())) + 1e-6
        qs.append(dot / den)
    return qs


def _score_sparkle(gray, gx, gy, tmpl, x, y):
    ts = tmpl.shape[0]
    qs = _quad_scores(gx, gy, tmpl, x, y)
    patch_g = gray[y : y + ts, x : x + ts]
    incc = float(cv2.matchTemplate(patch_g, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
    core = tmpl > 0.8
    ring = (cv2.dilate((tmpl > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (tmpl < 0.02)
    margin = float(np.median(patch_g[core]) - np.median(patch_g[ring])) if ring.any() else 0.0
    return min(qs), float(np.mean(qs)), incc, margin


def _probe_exact_slot(gray, gx, gy, cx_est, cy_est, r_est):
    """Kiểm tra đúng tọa độ chuẩn Gemini (±6px) dựa trên 2-3 góc phần tư rõ nhất (bắt cả logo trên xe trắng)."""
    h, w = gray.shape
    best = (-1.0, 0.0, cx_est, cy_est, r_est)
    for dr in (-2.0, 0.0, 2.0):
        r = max(16.0, r_est + dr)
        tmpl = _astroid_tmpl(r)
        ts = tmpl.shape[0]
        for dy in range(-6, 7, 2):
            for dx in range(-6, 7, 2):
                x0 = int(round(cx_est + dx - ts / 2.0))
                y0 = int(round(cy_est + dy - ts / 2.0))
                if x0 < 0 or y0 < 0 or x0 + ts > w or y0 + ts > h:
                    continue
                qs = sorted(_quad_scores(gx, gy, tmpl, x0, y0), reverse=True)
                top2 = 0.5 * (qs[0] + qs[1])
                top3 = (qs[0] + qs[1] + qs[2]) / 3.0
                if top2 > best[0]:
                    best = (top2, top3, x0 + ts / 2.0, y0 + ts / 2.0, r)
    return best


def detect_sparkles(rgb):
    h, w = rgb.shape[:2]
    m_side = min(w, h)
    rx = min(w, max(300, int(m_side * 0.30)))
    ry = min(h, max(300, int(m_side * 0.30)))
    ox, oy = w - rx, h - ry
    gray = cv2.cvtColor(rgb[oy:h, ox:w], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    r_min = max(18, int(round(m_side * 0.016)))
    r_max = min(130, int(round(m_side * 0.055)))
    step = max(2, (r_max - r_min) // 24)

    cands = []
    for r in range(r_min, r_max + 1, step):
        tmpl = _astroid_tmpl(float(r))
        ts = tmpl.shape[0]
        if ts >= ry or ts >= rx:
            continue
        tx = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3)
        ty = cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3)
        dot = cv2.matchTemplate(gx, tx, cv2.TM_CCORR) + cv2.matchTemplate(gy, ty, cv2.TM_CCORR)
        gmag2 = gx * gx + gy * gy
        tmask = ((tx * tx + ty * ty) > 0.01).astype(np.float32)
        tnorm = float(np.sqrt((tx * tx + ty * ty).sum())) + 1e-6
        gncc = dot / (np.sqrt(np.maximum(cv2.matchTemplate(gmag2, tmask, cv2.TM_CCORR), 1e-3)) * tnorm)

        gh, gw = gncc.shape
        yy, xx = np.mgrid[:gh, :gw]
        diag_ok = np.abs((w - (ox + xx + ts / 2.0)) - (h - (oy + yy + ts / 2.0))) <= max(24.0, 0.45 * r)
        gncc_m = np.where(diag_ok, gncc, -1.0)

        for _ in range(2):
            _, mx, _, loc = cv2.minMaxLoc(gncc_m)
            if mx < 0.25:
                break
            x, y = loc
            qmin, qmean, incc, margin = _score_sparkle(gray, gx, gy, tmpl, x, y)
            if qmin >= 0.22 and qmean >= 0.34 and incc >= 0.30 and margin >= 10.0:
                cands.append((qmin + qmean + incc, ox + x + ts / 2.0, oy + y + ts / 2.0, float(r)))
            gncc_m[max(0, y - r) : min(gh, y + r), max(0, x - r) : min(gw, x + r)] = -1.0

    cands.sort(reverse=True)
    kept = []
    for _, cx, cy, r in cands:
        if all(abs(cx - kx) > max(r, kr) * 0.85 or abs(cy - ky) > max(r, kr) * 0.85 for kx, ky, kr in kept):
            kept.append((cx, cy, r))

    # Dò thêm đúng 2 vị trí chuẩn (sao lùi trong min/6 & sao góc nhỏ 0.052*min) để bắt cả logo trên nền trắng
    for slot_cx, slot_cy, slot_r, t2_min, t3_min in (
        (w - m_side / 6.0, h - m_side / 6.0, m_side / 30.0, 0.215, 0.155),
        (w - m_side * 0.052, h - m_side * 0.052, m_side * 0.022, 0.28, 0.22),
    ):
        if any(abs(kx - slot_cx) < max(kr, slot_r) * 0.85 and abs(ky - slot_cy) < max(kr, slot_r) * 0.85 for kx, ky, kr in kept):
            continue
        top2, top3, cx_s, cy_s, r_s = _probe_exact_slot(gray, gx, gy, slot_cx - ox, slot_cy - oy, slot_r)
        if top2 >= t2_min and top3 >= t3_min:
            kept.append((ox + cx_s, oy + cy_s, r_s))

    return kept


def _ai_pill_tmpl(h_pill):
    w_pill = int(round(h_pill * 1.42))
    pad = 4
    canvas = np.zeros((h_pill + 2 * pad, w_pill + 2 * pad), dtype=np.uint8)
    r = h_pill // 2
    cv2.line(canvas, (pad + r, pad + r), (pad + w_pill - r, pad + r), 255, h_pill)
    scale = h_pill / 44.0
    thick = max(2, int(round(h_pill / 14.0)))
    (tw, th), _ = cv2.getTextSize("AI", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(canvas, "AI", ((canvas.shape[1] - tw) // 2, (canvas.shape[0] + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 40, thick, cv2.LINE_AA)
    return canvas.astype(np.float32)


def detect_ai_pill(rgb):
    h, w = rgb.shape[:2]
    rw, rh = min(w, 160), min(h, 140)
    ox, oy = w - rw, h - rh
    gray = cv2.cvtColor(rgb[oy:h, ox:w], cv2.COLOR_RGB2GRAY).astype(np.float32)
    best = (0.0, 0, 0, 0, 0)
    for hp in range(28, 56, 3):
        t = _ai_pill_tmpl(hp)
        th, tw = t.shape
        if th >= rh or tw >= rw:
            continue
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))
        if mx > best[0]:
            best = (float(mx), ox + loc[0], oy + loc[1], tw, th)
    return best[1:] if best[0] >= 0.62 else None


def va(net, device, img, m):
    h, w = m.shape
    ys, xs = np.nonzero(m)
    if h < 512 or w < 512:
        ph, pw = max(512, h), max(512, w)
        c = cv2.copyMakeBorder(img[:, :, :3], 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101)[:512, :512]
        k = cv2.copyMakeBorder(m, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)[:512, :512] / 255.0
        x, y, ch, cw = 0, 0, min(h, 512), min(w, 512)
    else:
        x = int(np.clip((xs.min() + xs.max()) // 2 - 256, 0, w - 512))
        y = int(np.clip((ys.min() + ys.max()) // 2 - 256, 0, h - 512))
        c, k = img[y : y + 512, x : x + 512, :3].copy(), m[y : y + 512, x : x + 512] / 255.0
        ch, cw = 512, 512
    with torch.no_grad():
        it = torch.from_numpy(c).permute(2, 0, 1)[None].float().to(device) / 255
        mt = torch.from_numpy(k).float()[None, None].to(device)
        o = net(it, mt)[0].permute(1, 2, 0).cpu().numpy() * 255
    f = np.maximum(cv2.GaussianBlur(k, (0, 0), 2), k)[..., None]
    out_patch = np.round(np.clip(o, 0, 255) * f + c * (1 - f)).astype(np.uint8)
    img[y : y + ch, x : x + cw, :3] = out_patch[:ch, :cw]


def main():
    ap = argparse.ArgumentParser(description="Xóa logo Gemini tự động, giữ nguyên độ nét.")
    ap.add_argument("src", nargs="+", type=Path, help="File ảnh hoặc thư mục ảnh")
    ap.add_argument("-o", "--output-dir", type=Path, default=None, help="Thư mục xuất ảnh")
    ap.add_argument("--sao-nho", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--sao-lon", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--nhan-ai", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.jit.load(str(Path(__file__).with_name("big-lama.pt")), map_location=device).eval()

    files = []
    for p in args.src:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(
                q for q in p.iterdir() if q.suffix.lower() in {".png", ".jpg", ".jpeg"} and not q.stem.endswith("_sach")
            ))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        im = Image.open(f)
        icc = im.info.get("icc_profile")
        img = np.array(im if im.mode in ("RGB", "RGBA") else im.convert("RGB"))
        h, w = img.shape[:2]
        rgb = img[:, :, :3]
        masks, tags = [], []

        sparkles = detect_sparkles(rgb)
        for cx, cy, r in sparkles:
            m = np.zeros((h, w), np.uint8)
            sao(m, cx, cy, r * 1.03)
            masks.append(m)
            tags.append(f"sao({cx:.0f},{cy:.0f},r={r:.0f})")

        pill = detect_ai_pill(rgb)
        if pill is not None:
            px, py, pw, ph = pill
            m = np.zeros((h, w), np.uint8)
            m[max(0, py - 6) : min(h, py + ph + 6), max(0, px - 6) : min(w, px + pw + 6)] = 255
            masks.append(m)
            tags.append(f"AI({px},{py},{pw}x{ph})")

        if args.sao_nho and not any(cx > w - 160 and cy > h - 160 for cx, cy, _ in sparkles):
            m = np.zeros((h, w), np.uint8); sao(m, w - 107, h - 106, 44, 0.72, 17); masks.append(m)
            tags.append("sao-nho(ep)")
        if args.sao_lon:
            m_side = min(w, h)
            cx_l, cy_l, r_l = w - m_side / 6.0, h - m_side / 6.0, m_side / 30.0
            if not any(abs(cx - cx_l) < r_l and abs(cy - cy_l) < r_l for cx, cy, _ in sparkles):
                m = np.zeros((h, w), np.uint8); sao(m, cx_l, cy_l, r_l * 1.03); masks.append(m)
                tags.append(f"sao-lon(ep:{cx_l:.0f},{cy_l:.0f},r={r_l:.0f})")
        if args.nhan_ai and pill is None:
            m = np.zeros((h, w), np.uint8); cv2.line(m, (w - 68, h - 50), (w - 48, h - 50), 255, 52); masks.append(m)
            tags.append("AI(ep)")

        if not masks:
            print("Bỏ qua (không thấy logo):", f.name)
            continue
        for m in masks:
            va(net, device, img, m)
        out = (args.output_dir / (f.stem + "_sach.png")) if args.output_dir else f.with_name(f.stem + "_sach.png")
        Image.fromarray(img).save(out, **({"icc_profile": icc} if icc else {}))
        print("Xong:", out.name, "->", ", ".join(tags))


if __name__ == "__main__":
    main()
