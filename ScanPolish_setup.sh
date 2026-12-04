#!/bin/bash
# ScanPolish by Urushihara v1.1 - installer
set -e
APP="$HOME/ScanPolish"
echo "=== ScanPolish by Urushihara v1.1 のインストールを始めます ==="
if ! command -v python3 >/dev/null 2>&1 || ! python3 --version >/dev/null 2>&1; then
  echo "Python3 がありません。表示される画面で「インストール」を押し、終わったらもう一度このコマンドを実行してください。"
  xcode-select --install 2>/dev/null || true
  exit 1
fi
mkdir -p "$APP"
cd "$APP"
[ -d venv ] || python3 -m venv venv
echo "必要な部品をインストールしています（数分かかることがあります）..."
./venv/bin/pip install -q --upgrade pip
./venv/bin/pip install -q --upgrade opencv-python-headless numpy pymupdf pillow
cat > scanpolish.py <<'PYEOF'
#!/usr/bin/env python3
"""ScanPolish by Urushihara - polish book-scanner pages.

Shadow removal, background whitening, picture protection, curve correction
(text lines / table rules / page edges, horizontal and vertical writing),
border trimming. Input: JPG/PNG/TIFF/PDF. Output: same format.

Usage:
    python scanpolish.py <file or folder> [...] [--strength weak|normal|strong]
                         [--color] [--bw] [--no-compare]
"""
import argparse
import datetime
import io
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

APP_NAME = "ScanPolish"
AUTHOR = "Urushihara"
VERSION = "1.1"
TITLE = f"{APP_NAME} by {AUTHOR} v{VERSION}"

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
OUT_DIR_NAME = "ScanPolish_仕上げ済み"
CMP_DIR_NAME = "ScanPolish_比較"

STRENGTH = {
    # black-point percentile for text pages, white clip level, gamma
    "weak":   {"black_pct": 0.3, "white_clip": 250, "gamma": 1.0},
    "normal": {"black_pct": 1.0, "white_clip": 238, "gamma": 1.15},
    "strong": {"black_pct": 2.5, "white_clip": 225, "gamma": 1.35},
}


# --------------------------------------------------------------------------
# Core image processing
# --------------------------------------------------------------------------
def estimate_background(img):
    """Estimate the paper brightness (lighting / gutter shadow) of a page.

    Returns (background BGR float32 full size, picture mask uint8 full size,
    picture area fraction).
    """
    h, w = img.shape[:2]
    scale = 900.0 / max(h, w)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

    # 1) Remove text: dilation keeps the bright paper and erases thin dark strokes
    k = max(5, int(round(min(sw, sh) / 90)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    nontext = cv2.dilate(small, ker)
    nontext = cv2.medianBlur(nontext, 5)

    # 2) Find paper: low colour saturation and smooth (no texture).
    #    Smooth shading such as the gutter shadow still counts as paper.
    hsv = cv2.cvtColor(nontext, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(nontext, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    texture = cv2.GaussianBlur(lap, (0, 0), 3)
    vmax = np.percentile(val, 97)
    paper = (sat < 70) & (texture < 6) & (val > 0.2 * vmax)

    # 3) Picture mask = everything that is not paper (cleaned up)
    pic = (~paper).astype(np.uint8) * 255
    pic = cv2.morphologyEx(pic, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    pic = cv2.morphologyEx(pic, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    # Drop tiny blobs (leftover big letters, dirt)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pic)
    min_area = 0.002 * sw * sh
    keep = np.zeros_like(pic)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    pic = keep
    pic_frac = float((pic > 0).mean())

    # 4) Fill picture areas with the surrounding paper level, then smooth
    grow = cv2.dilate(pic, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bg = nontext.astype(np.float32)
    if grow.any():
        bg = fill_under_pictures(bg, grow == 0)
    bg = cv2.GaussianBlur(bg, (0, 0), 4)

    bg_full = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    pic_full = cv2.resize(pic, (w, h), interpolation=cv2.INTER_NEAREST)
    return bg_full, pic_full, pic_frac


def fill_under_pictures(bg, paper):
    """Guess the paper level under pictures from the visible paper.

    The gutter shadow changes across the gutter but hardly along it, so the
    guess is spread mainly along the gutter direction (normalized convolution
    with a stretched Gaussian, from small to large scales).
    """
    w = paper.astype(np.float32)
    # Gutter direction: the shading varies less along the gutter
    gray = bg.mean(axis=2)
    colw = np.maximum(w.sum(axis=0), 1)
    roww = np.maximum(w.sum(axis=1), 1)
    col_prof = (gray * w).sum(axis=0) / colw
    row_prof = (gray * w).sum(axis=1) / roww
    vertical_gutter = np.std(col_prof[colw > 5]) >= np.std(row_prof[roww > 5])

    out = bg.copy()
    todo = ~paper
    for s in (4, 8, 16, 32, 64, 128, 256, 512):
        if not todo.any():
            break
        across = min(s, 6)
        sx, sy = (across, s) if vertical_gutter else (s, across)
        den = cv2.GaussianBlur(w, (0, 0), sigmaX=sx, sigmaY=sy)
        ok = todo & (den > 0.08)
        if ok.any():
            num = cv2.GaussianBlur(bg * w[..., None], (0, 0), sigmaX=sx, sigmaY=sy)
            out[ok] = num[ok] / den[ok][:, None]
            todo &= ~ok
    if todo.any():  # nothing usable along the gutter: use all directions
        den = cv2.GaussianBlur(w, (0, 0), 200)
        num = cv2.GaussianBlur(bg * w[..., None], (0, 0), 200)
        out[todo] = num[todo] / np.maximum(den[todo], 1e-3)[:, None]
    return out


def levels(x, black, white, gamma):
    """Map [black, white] -> [0, 255] with gamma (>1 darkens mid-tones)."""
    x = (x.astype(np.float32) - black) / max(1.0, white - black)
    x = np.clip(x, 0, 1) ** gamma
    return (x * 255 + 0.5).astype(np.uint8)


def polish(img, strength="normal", keep_color=False, bw=False):
    """Return (result image, page kind)."""
    p = STRENGTH[strength]
    bg, pic, pic_frac = estimate_background(img)

    # Divide by the background: lighting and gutter shadow become flat white
    flat = img.astype(np.float32) / np.maximum(bg, 1.0) * 255.0
    flat = np.clip(flat, 0, 255).astype(np.uint8)

    is_text_page = pic_frac < 0.02
    if is_text_page and not keep_color:
        g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        if bw:
            g = cv2.GaussianBlur(g, (3, 3), 0)
            _, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return out, "文字", pic
        black = np.percentile(g, p["black_pct"])
        out = levels(g, black, p["white_clip"], p["gamma"])
        return out, "文字", pic

    # Pages with pictures: keep colour, clean only the paper around them
    black = np.percentile(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), 0.2)
    paper_part = levels(flat, black, p["white_clip"], p["gamma"])
    photo_part = levels(flat, black * 0.5, 252, 1.0)  # gentle on pictures
    m = cv2.GaussianBlur(pic.astype(np.float32) / 255.0, (0, 0), 3)[..., None]
    out = (photo_part * m + paper_part * (1 - m)).astype(np.uint8)
    return out, ("写真・挿絵あり" if not is_text_page else "文字"), pic


# --------------------------------------------------------------------------
# Dewarp: straighten the page using text lines, table rules and page edges
# --------------------------------------------------------------------------
def _samples_along_x(lab, idx, bw, x0, y0, w, h, step):
    """Centre line (x, y) samples of one horizontal blob."""
    sub = (lab[y0:y0 + h, x0:x0 + w] == idx) & bw[y0:y0 + h, x0:x0 + w]
    pts = []
    for xs in range(0, w, step):
        col = sub[:, xs:xs + step]
        ys = np.nonzero(col.any(axis=1))[0]
        if len(ys) >= 2:
            pts.append((x0 + xs + step / 2.0, y0 + (ys[0] + ys[-1]) / 2.0))
    return np.array(pts, np.float32)


def find_guides(gray, pic, orig_gray=None):
    """Find curves that should be straight and horizontal on a flat page.

    Returns (list of point arrays in full-size pixels, source label).
    """
    H, W = gray.shape
    s = min(1.0, 1800.0 / max(H, W))
    g = cv2.resize(gray, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    pm = cv2.resize(pic, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = g.shape
    ink = (g < 140) & (pm == 0)
    bw = ink.astype(np.uint8)

    guides, kinds = [], []

    # --- table rules (long thin horizontal lines) ---
    rules = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 12), 1)))
    rules = cv2.dilate(rules, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 30 + 1, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(rules)
    for i in range(1, n):
        x0, y0, ww, hh, _a = st[i]
        if ww > 0.3 * w and hh < 0.05 * h:
            pts = _samples_along_x(lab, i, ink, x0, y0, ww, hh, max(4, w // 120))
            if len(pts) >= 8:
                guides.append(pts)
    if guides:
        kinds.append("表の罫線")
    vrules = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 12))))
    vrules = cv2.dilate(vrules, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    ink_text = ink & ~(rules > 0) & ~(vrules > 0)

    # --- character size ---
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink_text.astype(np.uint8))
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    ws = st[1:, cv2.CC_STAT_WIDTH]
    small = (hs > 3) & (hs < 0.06 * h) & (ws < 0.06 * w)
    if small.sum() >= 40:
        ch = int(np.clip(np.median(hs[small]), 4, 80))
        tb = ink_text.astype(np.uint8)
        # horizontal text lines
        hl = cv2.dilate(tb, cv2.getStructuringElement(cv2.MORPH_RECT, (int(4 * ch), 1)))
        nh, labh, sth, _ = cv2.connectedComponentsWithStats(hl)
        hlines = [i for i in range(1, nh)
                  if sth[i, 2] > 0.3 * w and sth[i, 3] < 2.5 * ch]
        # vertical text columns (Japanese tategaki)
        vl = cv2.dilate(tb, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(4 * ch))))
        nv, labv, stv, _ = cv2.connectedComponentsWithStats(vl)
        vcols = [i for i in range(1, nv)
                 if stv[i, 3] > 0.3 * h and stv[i, 2] < 2.5 * ch]

        if len(hlines) >= 3 and len(hlines) >= len(vcols):
            for i in hlines:
                x0, y0, ww, hh, _a = sth[i]
                pts = _samples_along_x(labh, i, ink_text, x0, y0, ww, hh, max(3, ch))
                if len(pts) >= 8:
                    guides.append(pts)
            kinds.append("文字の行（横書き）")
        elif len(vcols) >= 5:
            tops, bots = [], []
            for i in vcols:
                x0, y0, ww, hh, _a = stv[i]
                sub = (labv[y0:y0 + hh, x0:x0 + ww] == i) & ink_text[y0:y0 + hh, x0:x0 + ww]
                ys = np.nonzero(sub.any(axis=1))[0]
                if len(ys):
                    tops.append((x0 + ww / 2.0, y0 + ys[0]))
                    bots.append((x0 + ww / 2.0, y0 + ys[-1]))
            for arr in (tops, bots):
                if len(arr) >= 5:
                    guides.append(np.array(sorted(arr), np.float32))
            kinds.append("文字の列（縦書き）")

    # --- page edges (only when the scanner background is visible) ---
    og = g if orig_gray is None else cv2.resize(orig_gray, (w, h), interpolation=cv2.INTER_AREA)
    og = cv2.GaussianBlur(og, (5, 5), 0)
    paper = og > 0.45 * np.percentile(og, 95)
    for side in ("top", "bottom"):
        rows = paper if side == "top" else paper[::-1]
        if rows[0].mean() > 0.5:          # already cropped to the page
            continue
        first = np.argmax(rows, axis=0)
        valid = rows.any(axis=0) & (first > 0) & (first < 0.25 * h)
        if valid.mean() > 0.5:
            xs = np.nonzero(valid)[0][::max(1, w // 150)]
            ys = first[xs] if side == "top" else (h - 1 - first[xs])
            guides.append(np.stack([xs, ys], 1).astype(np.float32))
            if "ページのふち" not in kinds:
                kinds.append("ページのふち")

    guides = [gd / s for gd in guides]
    return guides, "・".join(kinds)


def fit_warp(guides, W, H):
    """Fit y_observed = offset_i + D(x, y). Returns coefficient list or None."""
    # Clean each guide on its own first (e.g. short columns in vertical text)
    cleaned = []
    for gd in guides:
        if len(gd) < 5:
            continue
        y = gd[:, 1]
        mad = np.median(np.abs(y - np.median(y))) + 1e-6
        keep = np.abs(y - np.median(y)) < max(4 * mad, 0.02 * H)
        for _ in range(3):
            if keep.sum() < 5:
                break
            deg = 3 if keep.sum() >= 12 else 1
            p = np.polyfit(gd[keep, 0], y[keep], deg)
            r = np.abs(np.polyval(p, gd[:, 0]) - y)
            m = np.median(r[keep]) + 1e-6
            keep = r < max(3 * m, 2.0)
        if keep.sum() >= 5:
            cleaned.append(gd[keep])
    good = [gd for gd in cleaned if np.ptp(gd[:, 0]) > 0.3 * W]
    if not good:
        return None
    ny = 2 if len(good) >= 6 else (1 if len(good) >= 2 else 0)
    terms = [(a, b) for a in (1, 2, 3) for b in range(ny + 1)]
    xs = np.concatenate([gd[:, 0] for gd in good])
    ys = np.concatenate([gd[:, 1] for gd in good])
    li = np.concatenate([np.full(len(gd), k) for k, gd in enumerate(good)])
    u, v = xs / W * 2 - 1, ys / H * 2 - 1
    A = np.zeros((len(xs), len(good) + len(terms)), np.float64)
    A[np.arange(len(xs)), li] = 1
    for j, (a, b) in enumerate(terms):
        A[:, len(good) + j] = u ** a * v ** b
    keep = np.ones(len(xs), bool)
    coef = None
    for _ in range(4):
        if keep.sum() < len(good) + len(terms) + 5:
            return None
        coef, *_ = np.linalg.lstsq(A[keep], ys[keep], rcond=None)
        res = np.abs(A @ coef - ys)
        mad = np.median(res[keep]) + 1e-6
        keep = res < max(4 * mad, 2.0)
    return [(a, b, c) for (a, b), c in zip(terms, coef[len(good):])]


def _eval_warp(coefs, x, y, W, H):
    u, v = x / W * 2 - 1, y / H * 2 - 1
    d = np.zeros_like(x, dtype=np.float32)
    for a, b, c in coefs:
        d += np.float32(c) * u ** a * v ** b
    return d


def dewarp(img, gray, pic, orig_gray=None):
    """Return (straightened image, description or None, params or None).

    params = (coefs, med, W, H): a point y_in of the input moves to
    y_out = y_in - (D(x, y_in) - med) in the output.
    """
    H, W = gray.shape
    guides, kind = find_guides(gray, pic, orig_gray)
    coefs = fit_warp(guides, W, H)
    if not coefs:
        return img, None, None
    # Coarse grid, then upscale the map (fast and smooth)
    gw, gh = max(2, W // 4), max(2, H // 4)
    gx, gy = np.meshgrid(np.linspace(0, W - 1, gw, dtype=np.float32),
                         np.linspace(0, H - 1, gh, dtype=np.float32))
    d0 = _eval_warp(coefs, gx, gy, W, H)
    med = float(np.median(d0))          # whole-page vertical shift: ignore
    span = float(np.ptp(d0))
    if span < 1.5 or span > 0.08 * H:     # nothing to fix / implausible
        return img, None, None
    ysrc = gy.copy()
    for _ in range(3):
        d = _eval_warp(coefs, gx, ysrc, W, H) - med
        ysrc = gy + d
    map_y = cv2.resize(ysrc, (W, H), interpolation=cv2.INTER_LINEAR)
    map_x = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    fill = 255 if img.ndim == 2 else (255, 255, 255)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out, kind, (coefs, med, W, H)


def trim_dark_border(img):
    """Cut away dark scanner background around the page, if any."""
    out, _off = trim_dark_border_box(img)
    return out


def trim_dark_border_box(img):
    """Same as trim_dark_border, also returns the (x0, y0) offset of the cut."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # scanner mat = dark, smooth area that touches the image border
    sm = cv2.GaussianBlur(g, (0, 0), 3).astype(np.float32)
    var = cv2.GaussianBlur(sm * sm, (0, 0), 6) - cv2.GaussianBlur(sm, (0, 0), 6) ** 2
    dark = ((sm < 0.45 * np.percentile(g, 95)) & (var < 150)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    H, W = g.shape
    mat = np.zeros_like(dark, bool)
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            mat |= lab == i
    if not mat.any():
        return img, (0, 0)
    rows = mat.mean(axis=1) < 0.5
    cols = mat.mean(axis=0) < 0.5
    if not rows.any() or not cols.any():
        return img, (0, 0)
    def longest_run(mask):
        best, start, cur = (0, len(mask)), None, 0
        bl = 0
        for i, m in enumerate(list(mask) + [False]):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if i - start > bl:
                    bl, best = i - start, (start, i)
                start = None
        return best
    y0, y1 = longest_run(rows)
    x0, x1 = longest_run(cols)
    if (y1 - y0) < 0.6 * g.shape[0] or (x1 - x0) < 0.6 * g.shape[1]:
        return img, (0, 0)
    m = int(0.004 * max(H, W)) + 2   # shave the thin dark edge line
    y0 = y0 + m if y0 > 0 else y0
    x0 = x0 + m if x0 > 0 else x0
    y1 = y1 - m if y1 < H else y1
    x1 = x1 - m if x1 < W else x1
    return img[y0:y1, x0:x1], (x0, y0)


def process_page(img, args, with_geometry=False):
    """Polish one page.

    Returns (image, description), or with with_geometry=True
    (image, description, geometry) where geometry tells how a point of the
    input image moves to the output image (used to carry PDF text over).
    """
    out, kind, pic = polish(img, args.strength, args.color, args.bw)
    note = ""
    warp = None
    if not args.no_dewarp:
        g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        og = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out, used, warp = dewarp(out, g, pic, og)
        if used:
            note = f"・歪み補正（{used}）"
    offset = (0, 0)
    if not args.no_trim:
        out, offset = trim_dark_border_box(out)
    if with_geometry:
        return out, kind + note, {"warp": warp, "offset": offset}
    return out, kind + note


def map_point(x, y, geometry):
    """Input-image pixel (x, y) -> output-image pixel, using process_page geometry."""
    warp = geometry["warp"]
    if warp is not None:
        coefs, med, W, H = warp
        d = _eval_warp(coefs, np.float32(x), np.float32(y), W, H)
        y = y - (float(d) - med)
    ox, oy = geometry["offset"]
    return x - ox, y - oy


# --------------------------------------------------------------------------
# File handling
# --------------------------------------------------------------------------
def _to_pil(img):
    if img.ndim == 2:
        return Image.fromarray(img, "L")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def encode_jpeg(img, dpi=None, quality=92):
    buf = io.BytesIO()
    kw = {"quality": quality, "optimize": True}
    if dpi:
        kw["dpi"] = dpi
    _to_pil(img).save(buf, "JPEG", **kw)
    return buf.getvalue()


def encode_image(img, suffix, dpi=None):
    """Encode in the same format as the input file (by its extension)."""
    ext = suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return encode_jpeg(img, dpi)
    buf = io.BytesIO()
    kw = {"dpi": dpi} if dpi else {}
    if ext == ".png":
        _to_pil(img).save(buf, "PNG", compress_level=6, **kw)       # lossless
    elif ext in (".tif", ".tiff"):
        _to_pil(img).save(buf, "TIFF", compression="tiff_lzw", **kw)  # lossless
    else:
        raise ValueError(f"対応していない形式です: {suffix}")
    return buf.getvalue()


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    dpi = None
    try:
        with Image.open(path) as im:
            dpi = im.info.get("dpi")
    except Exception:
        pass
    return img, dpi


def make_compare(before, after, path):
    def to_bgr(x):
        return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x
    b, a = to_bgr(before), to_bgr(after)
    hh = 1400
    b = cv2.resize(b, (int(b.shape[1] * hh / b.shape[0]), hh), interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, (int(a.shape[1] * hh / a.shape[0]), hh), interpolation=cv2.INTER_AREA)
    gap = np.full((hh, 20, 3), 128, np.uint8)
    path.write_bytes(encode_jpeg(np.hstack([b, gap, a]), quality=85))


def page_image(doc, page):
    """Get the page as an image: use the embedded scan if it fills the page.

    Returns (image, to_pixel) where to_pixel(point) converts a PDF point of
    the page (as given by text extraction) to a pixel of the image.
    """
    imgs = page.get_images(full=True)
    if len(imgs) == 1 and page.rotation == 0:
        xref = imgs[0][0]
        rects = page.get_image_rects(xref)
        if rects:
            r = rects[0]
            if r.width * r.height >= 0.9 * page.rect.width * page.rect.height:
                info = doc.extract_image(xref)
                arr = np.frombuffer(info["image"], np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    ih, iw = img.shape[:2]
                    sx, sy = iw / r.width, ih / r.height

                    def to_pixel(p, r=r, sx=sx, sy=sy):
                        return (p.x - r.x0) * sx, (p.y - r.y0) * sy
                    return img, to_pixel
    dpi = 300
    pix = page.get_pixmap(dpi=dpi)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    elif pix.n == 1:
        img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    rot = page.rotation_matrix
    k = dpi / 72.0

    def to_pixel(p, rot=rot, k=k):
        q = p * rot
        return q.x * k, q.y * k
    return img, to_pixel


_TEXT_FONT = None


def carry_text(src_page, new_page, to_pixel, geometry, out_shape):
    """Copy the text of the original page as invisible text onto the new page.

    Returns (characters on the original page, characters placed).
    """
    global _TEXT_FONT
    raw = src_page.get_text("rawdict")
    chars = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            d = line.get("dir", (1, 0))
            for span in line["spans"]:
                for ch in span.get("chars", []):
                    if ch["c"].strip():
                        chars.append((ch["c"], ch["origin"], span["size"], d))
    if not chars:
        return 0, 0
    if _TEXT_FONT is None:
        _TEXT_FONT = pymupdf.Font("japan")   # covers Japanese and Latin
    oh, ow = out_shape[:2]
    kx = new_page.rect.width / ow            # output pixel -> PDF point
    ky = new_page.rect.height / oh
    # size of 1 point of the original page in output points (for font size)
    x0, y0 = to_pixel(pymupdf.Point(0, 0))
    x1, y1 = to_pixel(pymupdf.Point(0, 10))
    x2, y2 = to_pixel(pymupdf.Point(10, 0))
    size_k = (np.hypot(x1 - x0, y1 - y0) / 10.0) * ky
    # Keep the writing direction of each line (rotated pages, tategaki):
    # insert_text(rotate=a) writes in direction (cos a, -sin a).
    dirs = {0: (1, 0), 90: (0, -1), 180: (-1, 0), 270: (0, 1)}
    tw = pymupdf.TextWriter(new_page.rect)    # fast path for normal direction
    placed = 0
    for c, origin, size, d in chars:
        o = pymupdf.Point(origin)
        px, py = to_pixel(o)
        ex, ey = to_pixel(o + pymupdf.Point(d) * 5)
        v = (ex - px, ey - py)
        ang = max(dirs, key=lambda k: dirs[k][0] * v[0] + dirs[k][1] * v[1])
        qx, qy = map_point(px, py, geometry)
        x, y = qx * kx, qy * ky
        if not (0 <= x <= new_page.rect.width and 0 <= y <= new_page.rect.height):
            continue                          # cut away by trimming
        fs = max(1.0, size * size_k)
        if ang == 0:
            tw.append((x, y), c, font=_TEXT_FONT, fontsize=fs)
        else:
            new_page.insert_text((x, y), c, fontname="japan", fontsize=fs,
                                 rotate=ang, render_mode=3)
        placed += 1
    if placed:
        tw.write_text(new_page, render_mode=3)    # 3 = invisible text
    return len(chars), placed


def process_image_file(path, out_dir, cmp_dir, args, log):
    img, dpi = read_image(path)
    if img is None:
        raise ValueError(f"画像を読み込めませんでした: {path.name}")
    out, kind = process_page(img, args)
    out_path = out_dir / (path.stem + path.suffix)   # same format and extension
    out_path.write_bytes(encode_image(out, path.suffix, dpi))
    if cmp_dir:
        make_compare(img, out, cmp_dir / (path.stem + "_比較.jpg"))
    print(f"  ✓ {path.name}（{kind}ページ）")


def process_pdf(path, out_dir, cmp_dir, args, log):
    src = pymupdf.open(str(path))
    dst = pymupdf.open()
    total = len(src)
    text_pages, lost_pages = 0, []
    for i, page in enumerate(src, 1):
        img, to_pixel = page_image(src, page)
        out, kind, geometry = process_page(img, args, with_geometry=True)
        newp = dst.new_page(width=page.rect.width, height=page.rect.height)
        newp.insert_image(newp.rect, stream=encode_jpeg(out))
        text_note = ""
        try:
            n_src, n_put = carry_text(page, newp, to_pixel, geometry, out.shape)
            if n_src:
                text_pages += 1
                if n_put == 0:
                    lost_pages.append(i)
                    text_note = "・文字を引き継げませんでした"
                else:
                    text_note = "・文字を引き継ぎ"
        except Exception:
            lost_pages.append(i)
            text_note = "・文字を引き継げませんでした"
            log.add(path, traceback.format_exc(), f"{i} ページ目の文字の引き継ぎ")
        if cmp_dir and (i <= 5 or i % 20 == 0):
            make_compare(img, out, cmp_dir / f"{path.stem}_p{i:04d}_比較.jpg")
        print(f"  ✓ {path.name}  {i}/{total} ページ（{kind}{text_note}）", flush=True)
    out_path = out_dir / (path.stem + ".pdf")
    dst.save(str(out_path), garbage=3, deflate=True)
    dst.close()
    src.close()
    if text_pages:
        print(f"  文字（テキスト）付きのページ：{text_pages} ページ")
    if lost_pages:
        nums = ", ".join(str(n) for n in lost_pages)
        print(f"  ！ 文字を引き継げなかったページ：{nums}")


class ErrorLog:
    """Collect full error texts; write them to a text file in the app folder."""

    def __init__(self, args):
        self.path = None
        self.args = args
        self.count = 0

    def add(self, target, text, where="処理"):
        self.count += 1
        if self.path is None:
            folder = Path(__file__).resolve().parent
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = folder / f"エラー記録_{stamp}.txt"
            with open(self.path, "w", encoding="utf-8") as fp:
                fp.write(f"{TITLE} エラー記録\n")
                fp.write(f"作成日時: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
                fp.write(f"Python: {sys.version.split()[0]} / OS: {sys.platform}\n")
                fp.write(f"設定: {vars(self.args)}\n")
        with open(self.path, "a", encoding="utf-8") as fp:
            fp.write("\n" + "=" * 60 + "\n")
            fp.write(f"日時: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
            fp.write(f"対象ファイル: {target}\n")
            fp.write(f"場所: {where}\n")
            fp.write("-" * 60 + "\n")
            fp.write(text)


def collect(inputs):
    files = []
    for s in inputs:
        p = Path(s.strip().strip("'\"")).expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir()
                            if f.suffix.lower() in IMG_EXT | {".pdf"}
                            and not f.name.startswith("."))
        elif p.is_file():
            files.append(p)
        else:
            print(f"  × 見つかりません: {s}")
    return files


def main():
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("inputs", nargs="+", help="JPG/PNG/TIFF/PDF file(s) or folder(s)")
    ap.add_argument("--strength", choices=STRENGTH.keys(), default="normal")
    ap.add_argument("--color", action="store_true", help="keep colour on text pages")
    ap.add_argument("--bw", action="store_true", help="black & white for text pages")
    ap.add_argument("--no-compare", action="store_true", help="skip comparison images")
    ap.add_argument("--no-dewarp", action="store_true", help="skip curve correction")
    ap.add_argument("--no-trim", action="store_true", help="skip border trimming")
    ap.add_argument("--notify", action="store_true", help="macOS notification + open folder")
    args = ap.parse_args()

    print("=" * 50)
    print(f"  {TITLE}")
    print("=" * 50)
    files = collect(args.inputs)
    if not files:
        print("処理するファイルがありません。")
        return 1

    log = ErrorLog(args)
    label = {"weak": "弱", "normal": "標準", "strong": "強"}[args.strength]
    print(f"{len(files)} 個のファイルを処理します（補正の強さ：{label}）\n")
    for f in files:
        out_dir = f.parent / OUT_DIR_NAME
        out_dir.mkdir(exist_ok=True)
        cmp_dir = None
        if not args.no_compare:
            cmp_dir = f.parent / CMP_DIR_NAME
            cmp_dir.mkdir(exist_ok=True)
        try:
            if f.suffix.lower() == ".pdf":
                process_pdf(f, out_dir, cmp_dir, args, log)
            elif f.suffix.lower() in IMG_EXT:
                process_image_file(f, out_dir, cmp_dir, args, log)
            else:
                raise ValueError(f"対応していない形式です: {f.name}")
        except Exception:  # show the full text, then go on with the next file
            text = traceback.format_exc()
            print(f"  × エラー: {f.name}")
            print(text, flush=True)
            log.add(f, text)

    print("\n完了しました。")
    if log.path:
        print(f"！ エラーが {log.count} 件ありました。エラーの全文はこのファイルに残しました：")
        print(f"   {log.path}")
    if args.notify and sys.platform == "darwin":
        import subprocess
        subprocess.run(["osascript", "-e",
                        f'display notification "{len(files)} 個のファイルの補正が終わりました" '
                        f'with title "{TITLE}"'])
        for d in sorted({f.parent / OUT_DIR_NAME for f in files}):
            subprocess.run(["open", str(d)])
    print(f"仕上がり：元のファイルと同じ場所の「{OUT_DIR_NAME}」フォルダ")
    if not args.no_compare:
        print(f"比較画像：「{CMP_DIR_NAME}」フォルダ（左＝補正前、右＝補正後）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
cat > app.applescript <<'ASEOF'
property appTitle : "ScanPolish by Urushihara v1.1"

on run
	set c to button returned of (display dialog "補正するものを選んでください。" & return & return & "（このアイコンに PDF / JPG やフォルダをドラッグしても使えます）" with title appTitle buttons {"キャンセル", "フォルダを選ぶ", "ファイルを選ぶ"} default button 3 cancel button 1)
	if c is "ファイルを選ぶ" then
		set theItems to choose file with prompt "PDF / JPG を選んでください（複数選べます）" with multiple selections allowed
	else
		set theItems to {choose folder with prompt "フォルダを選んでください"}
	end if
	processItems(theItems)
end run

on open theItems
	processItems(theItems)
end open

on processItems(theItems)
	set s to button returned of (display dialog "補正の強さを選んでください。" with title appTitle buttons {"弱", "標準", "強"} default button "標準")
	if s is "弱" then
		set st to "weak"
	else if s is "強" then
		set st to "strong"
	else
		set st to "normal"
	end if
	set w to button returned of (display dialog "歪み補正（曲がった行をまっすぐにする）をしますか？" with title appTitle buttons {"しない", "する"} default button "する")
	set extra to ""
	if w is "しない" then set extra to " --no-dewarp"
	set homeDir to POSIX path of (path to home folder)
	set args to ""
	repeat with f in theItems
		set args to args & " " & quoted form of (POSIX path of f)
	end repeat
	set cmd to "clear; " & quoted form of (homeDir & "ScanPolish/venv/bin/python") & " " & quoted form of (homeDir & "ScanPolish/scanpolish.py") & args & " --strength " & st & extra & " --notify; echo; echo '終わりました。このウィンドウは閉じてかまいません。'"
	tell application "Terminal"
		activate
		do script cmd
	end tell
end processItems
ASEOF
if [ -d "$HOME/Desktop/ScanPolish.app" ]; then
  mv "$HOME/Desktop/ScanPolish.app" "$APP/old_app_$(date +%s).app"
fi
osacompile -o "$HOME/Desktop/ScanPolish.app" app.applescript
if [ -f "$HOME/Desktop/ScanPolish.command" ]; then
  mv "$HOME/Desktop/ScanPolish.command" "$APP/old_ScanPolish.command"
fi
echo ""
echo "=== インストール完了（ScanPolish by Urushihara v1.1） ==="
echo "デスクトップの「ScanPolish」アイコンに PDF / JPG / PNG / TIFF やフォルダをドラッグすると補正が始まります。"
echo "（アイコンをダブルクリックしてファイルを選ぶこともできます）"
