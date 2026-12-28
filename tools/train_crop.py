"""Trains a tiny 4-corner card detector (MobileNetV3-Small -> models/cardcrop.onnx) to straighten sleeved,
glare-heavy, or binder-page cards where classical HSV/Canny edge detection falls back to a rough box.

Training data requires zero manual labelling:
- Official card scans composited onto synthetic desks, dark mats, binder-page grids, and sleeved cards with specular
  glare, shadows, and random 3D perspective warps (exact 4-corner ground truth).
- Real binder photos, fronts and backs, where classical cardcrop already found a confident card outline (with random
  crop/flip/color jitter). Photos where it didn't have no label and are never trained on; a tenth of the copies (fold 0,
  by a hash of the copy id) is held out for tools/eval_crop.py and another tenth (fold 1) picks the best epoch.
- With --back-scans, straightened card backs from those training photos join the scans in the synthetic composites,
  so dark card backs on dark binder pages are seen in every pose, not just the ones photographed.
- Negative examples (plain backgrounds, non-card shapes, wrong aspect ratios) so non-card photos are rejected.

    uv run --with torch --with timm --with onnx python tools/train_crop.py ~/iris-train/live --out cardcrop.onnx

The labels must come from the classical detector alone (IRIS_ML_CROP=0), or the shipped model would label its own
training photos.
"""

import argparse
import copy
import hashlib
import math
import os
import pickle
import random
import sqlite3
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ["IRIS_ML_CROP"] = "0"

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cardcrop import CARD_RATIO, ML_MEAN, ML_SIZE, ML_STD, _detect, _order_corners, _refine_ml_quad_lab
from app.photos import decode_photo

IMG_SIZE = ML_SIZE
ARCH = "mobilenetv3_small_100.lamb_in1k"
MEAN = ML_MEAN
STD = ML_STD
REAL_SIZE = 512
FOLDS = 10
EVAL_FOLD, VAL_FOLD = 0, 1
SCAN_THUMB = (220, 320)


def fold(copy_id: int) -> int:
    return int(hashlib.md5(str(copy_id).encode()).hexdigest(), 16) % FOLDS


def _label_one(job: tuple[int, str, str]) -> dict | None:
    """One photo shrunk to REAL_SIZE (as JPEG bytes) with the classical detector's confident corners at that size, or
    None when it found no confident outline."""
    copy_id, side, path = job
    cv2.setNumThreads(1)
    try:
        im = decode_photo(Path(path).read_bytes())
    except ValueError:
        print(f"skipping unreadable {path}", flush=True)
        return None
    corners, _, _, rgb, _ = _detect(im)
    rgb = np.asarray(im) if rgb is None else rgb
    if corners is not None:
        # Snap classical inner-border corners out to the physical outer card rim so real & synthetic labels agree.
        corners = _refine_ml_quad_lab(rgb, corners)
    h, w = rgb.shape[:2]
    s = min(1.0, REAL_SIZE / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return {"copy": copy_id, "side": side, "photo": Path(path).name, "jpg": jpg.tobytes(),
            "corners": None if corners is None else (corners * s).astype(np.float32)}


def label_photos(data_dir: Path, cache: Path | None = None, workers: int = 8) -> list[dict]:
    """Every front and back photo in the data folder with its classical label (see _label_one), cached when asked."""
    if cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    import multiprocessing as mp

    db = sqlite3.connect(f"file:{data_dir / 'iris.db'}?mode=ro", uri=True)
    jobs = []
    for copy_id, front, back in db.execute("SELECT id, front_photo, back_photo FROM copies ORDER BY id"):
        for side, photo in (("front", front), ("back", back)):
            if photo:
                p = next((q for q in (data_dir / "photos/originals" / photo, data_dir / "photos" / photo) if q.exists()), None)
                if p:
                    jobs.append((copy_id, side, str(p)))
    with mp.get_context("fork").Pool(workers) as pool:
        out = [r for r in pool.map(_label_one, jobs, chunksize=8) if r is not None]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
    return out


def decode_small(rec: dict) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(rec["jpg"], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def flatten(rgb: np.ndarray, corners: np.ndarray, size: tuple[int, int] = SCAN_THUMB) -> np.ndarray:
    """The card inside corners warped flat to size (w, h), like a scan."""
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(corners.astype(np.float32), dst), (w, h),
                               flags=cv2.INTER_AREA)


def _to_target(rgb: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Letterboxes rgb to IMG_SIZE and maps card corners into normalised canonical order."""
    canvas, scale, pad_x, pad_y = letterbox(rgb, IMG_SIZE)
    mapped = pts * scale + np.array([pad_x, pad_y], dtype=np.float32)
    return canvas, (canonical_quad(mapped) / IMG_SIZE).reshape(-1)


def letterbox(rgb: np.ndarray, size: int = IMG_SIZE) -> tuple[np.ndarray, float, float, float]:
    """Resizes rgb to fit inside size×size keeping aspect ratio, padded with mid-grey.
    Returns (canvas, scale, pad_x, pad_y) such that canvas_x = img_x * scale + pad_x."""
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, float(pad_x), float(pad_y)


def canonical_quad(pts: np.ndarray) -> np.ndarray:
    """Deterministic geometric ordering matching app.cardcrop._score: TL, TR, BR, BL with short side first."""
    q = _order_corners(pts.astype(np.float32))
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)
    side_a = (lengths[0] + lengths[2]) / 2
    side_b = (lengths[1] + lengths[3]) / 2
    if side_a > side_b:
        q = np.roll(q, -1, axis=0)
    return q


def _random_bg(h: int, w: int, rng: np.random.Generator, scans: list[np.ndarray]) -> np.ndarray:
    """Diverse synthetic table, wood, playmat, cloth, or binder-page backgrounds."""
    kind = int(rng.integers(0, 6))
    if kind == 0:  # solid or gradient surface (dark mat, white desk, coloured table)
        c1 = rng.uniform(15, 240, 3)
        c2 = np.clip(c1 + rng.uniform(-50, 50, 3), 0, 255)
        t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        bg = c1 * (1 - t) + c2 * t
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
    elif kind == 1:  # wood grain streaks
        base = rng.uniform([80, 55, 35], [210, 175, 130])
        bg = np.tile(base, (h, w, 1)).astype(np.float32)
        freq = rng.uniform(0.03, 0.12)
        ys = np.arange(h, dtype=np.float32)[:, None]
        xs = np.arange(w, dtype=np.float32)[None, :]
        a, b = (ys, xs) if rng.random() < 0.5 else (xs, ys)
        wave = np.sin(a * freq + np.sin(b * 0.02) * 3.0)
        bg += wave[:, :, None] * rng.uniform(8, 25)
    elif kind == 2:  # noisy cloth / playmat texture
        base = rng.uniform(20, 210, 3)
        noise = cv2.resize(rng.normal(0, rng.uniform(8, 28), (h // 4, w // 4, 3)).astype(np.float32), (w, h))
        bg = np.clip(base + noise, 0, 255)
    elif kind == 3:  # binder pocket page (dark/black with neighbour cards peeking on edges)
        bg = np.full((h, w, 3), rng.uniform(15, 55), dtype=np.float32)
        for dx, dy in ((-w * 0.78, 0), (w * 0.78, 0), (0, -h * 0.82), (0, h * 0.82)):
            if rng.random() < 0.65 and scans:
                other = scans[int(rng.integers(0, len(scans)))]
                cw = int(w * rng.uniform(0.55, 0.75))
                ch = int(cw * CARD_RATIO)
                oh = cv2.resize(other, (cw, ch), interpolation=cv2.INTER_AREA)
                x0 = int(w / 2 + dx - cw / 2)
                y0 = int(h / 2 + dy - ch / 2)
                sx0, sy0 = max(0, -x0), max(0, -y0)
                dx0, dy0 = max(0, x0), max(0, y0)
                cw2 = min(cw - sx0, w - dx0)
                ch2 = min(ch - sy0, h - dy0)
                if cw2 > 4 and ch2 > 4:
                    bg[dy0:dy0 + ch2, dx0:dx0 + cw2] = oh[sy0:sy0 + ch2, sx0:sx0 + cw2]
    elif kind == 4:  # two-tone / table edge split
        c1, c2 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
        bg = np.tile(c1, (h, w, 1)).astype(np.float32)
        ang = rng.uniform(0, math.pi)
        offset = rng.uniform(0.2, 0.8) * (w * math.cos(ang) + h * math.sin(ang))
        yy, xx = np.mgrid[0:h, 0:w]
        bg[xx * math.cos(ang) + yy * math.sin(ang) > offset] = c2
    else:  # low-freq random blobs (carpet/desk clutter)
        small = rng.uniform(20, 230, (8, 8, 3)).astype(np.float32)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    bg += rng.normal(0, rng.uniform(1, 7), bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _add_sleeve_and_glare(img: np.ndarray, corners: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Applies realistic translucent plastic sleeve reflections, haze, and linear glare bars."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Linear/diagonal glare bar (very common on overhead room lights & sleeves)
    if rng.random() < 0.65:
        n_bars = int(rng.integers(1, 3))
        for _ in range(n_bars):
            ang = rng.uniform(0, math.pi)
            cx, cy = rng.uniform(0.1 * w, 0.9 * w), rng.uniform(0.1 * h, 0.9 * h)
            dist = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
            width = rng.uniform(8, 45)
            intensity = rng.uniform(35, 160)
            out += intensity * np.exp(-(dist ** 2) / (2 * width ** 2))[:, :, None]
    # Soft circular lamp spot
    if rng.random() < 0.45:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(20, 90)
        out += rng.uniform(40, 150) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[:, :, None]
    # Uneven room lighting gradient
    gx = np.linspace(rng.uniform(-30, 30), rng.uniform(-30, 30), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(-25, 25), rng.uniform(-25, 25), h, dtype=np.float32)[:, None, None]
    out = out * rng.uniform(0.75, 1.2) + gx + gy
    # Binder pocket plastic seam (thin translucent highlight line crossing near/over card)
    if rng.random() < 0.25:
        if rng.random() < 0.5:
            sx = int(rng.uniform(0.05 * w, 0.95 * w))
            out[:, max(0, sx - 1):min(w, sx + 2)] += rng.uniform(25, 65)
        else:
            sy = int(rng.uniform(0.05 * h, 0.95 * h))
            out[max(0, sy - 1):min(h, sy + 2), :] += rng.uniform(25, 65)
    # Occasional finger/thumb edge occlusion touching a card side (common in handheld binder photos)
    if rng.random() < 0.18 and len(corners) == 4:
        edge_i = int(rng.integers(0, 4))
        a, b = corners[edge_i], corners[(edge_i + 1) % 4]
        pt = a + rng.uniform(0.25, 0.75) * (b - a)
        skin = rng.uniform([155, 110, 85], [225, 185, 155]).astype(np.float32)
        rad_x = max(6, int(w * rng.uniform(0.04, 0.09)))
        rad_y = max(6, int(h * rng.uniform(0.03, 0.07)))
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (int(pt[0]), int(pt[1])), (rad_x, rad_y), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None]
        out = out * (1.0 - mask) + skin * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def make_synthetic(scans: list[np.ndarray], rng: np.random.Generator, negative: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Generates a 256×256 RGB training image, canonical normalised 4 corners (8,), and has_card flag."""
    # Random photo aspect ratio (portrait 3:4, 9:16, square, or landscape 4:3)
    aspect = float(rng.choice([0.56, 0.75, 0.75, 0.75, 1.0, 1.33]))
    if aspect <= 1.0:
        ph, pw = IMG_SIZE, max(128, round(IMG_SIZE * aspect))
    else:
        pw, ph = IMG_SIZE, max(128, round(IMG_SIZE / aspect))
    bg = _random_bg(ph, pw, rng, scans)

    if negative:
        # Either empty surface or a non-card shape (square, circle, wrong ratio)
        if rng.random() < 0.65:
            color = tuple(int(c) for c in rng.uniform(20, 240, 3))
            if rng.random() < 0.5:
                s = int(min(pw, ph) * rng.uniform(0.35, 0.75))
                x0 = int(rng.uniform(0, max(1, pw - s)))
                y0 = int(rng.uniform(0, max(1, ph - s)))
                cv2.rectangle(bg, (x0, y0), (x0 + s, y0 + s), color, -1)
            else:
                r = int(min(pw, ph) * rng.uniform(0.15, 0.4))
                cv2.circle(bg, (pw // 2, ph // 2), r, color, -1)
        canvas, _, _, _ = letterbox(bg, IMG_SIZE)
        return canvas, np.zeros(8, dtype=np.float32), 0.0

    card = scans[int(rng.integers(0, len(scans)))]
    ch, cw = card.shape[:2]

    # Optionally wrap the scan in a synthetic sleeve (clear/coloured border slightly larger than card)
    sleeved = rng.random() < 0.6
    if sleeved:
        pad_lr = int(cw * rng.uniform(0.03, 0.09))
        pad_tb = int(ch * rng.uniform(0.03, 0.08))
        sleeve_col = tuple(int(c) for c in (rng.uniform(195, 245, 3) if rng.random() < 0.5 else rng.uniform(15, 90, 3)))
        wrapped = cv2.copyMakeBorder(card, pad_tb, pad_tb, pad_lr, pad_lr, cv2.BORDER_CONSTANT, value=sleeve_col)
        # Subtle sleeve inner haze
        haze = rng.uniform(0.03, 0.18)
        wrapped = np.clip(wrapped.astype(np.float32) * (1 - haze) + 235 * haze, 0, 255).astype(np.uint8)
        # Glossy sleeve seam along left/right edge
        seam = int(max(1, pad_lr * 0.4))
        for sl in (slice(None, seam), slice(-seam, None)):
            boost = int(rng.uniform(25, 70))
            wrapped[:, sl] = np.clip(wrapped[:, sl].astype(np.int16) + boost, 0, 255).astype(np.uint8)
        src_img = wrapped
        card_src = np.array([[pad_lr, pad_tb], [pad_lr + cw - 1, pad_tb],
                             [pad_lr + cw - 1, pad_tb + ch - 1], [pad_lr, pad_tb + ch - 1]], dtype=np.float32)
    else:
        src_img = card
        card_src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)

    # Target card size & pose inside (pw, ph)
    rot90 = int(rng.choice([0, 0, 0, 0, 180, 90, 270]))
    tilt = float(rng.uniform(-22, 22))
    angle = math.radians(rot90 + tilt)
    max_h = ph * rng.uniform(0.55, 0.90)
    max_w = pw * rng.uniform(0.55, 0.90)
    if rot90 in (90, 270):
        th = min(max_w, max_h * CARD_RATIO)
        tw = th / CARD_RATIO
    else:
        th = min(max_h, max_w * CARD_RATIO)
        tw = th / CARD_RATIO

    # Base rectangle centred at origin
    base = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]], dtype=np.float32)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = base @ rot.T
    # Add perspective keystone distortion
    pts += rng.normal(0, min(tw, th) * 0.035, size=(4, 2)).astype(np.float32)
    # Place inside frame with margin
    min_xy, max_xy = pts.min(axis=0), pts.max(axis=0)
    margin_x = max(2.0, (pw - (max_xy[0] - min_xy[0])) / 2)
    margin_y = max(2.0, (ph - (max_xy[1] - min_xy[1])) / 2)
    cx = pw / 2 + rng.uniform(-margin_x * 0.75, margin_x * 0.75)
    cy = ph / 2 + rng.uniform(-margin_y * 0.75, margin_y * 0.75)
    dst_card = pts + np.array([cx, cy], dtype=np.float32)
    # Keep all 4 corners inside photo bounds
    min_xy, max_xy = dst_card.min(axis=0), dst_card.max(axis=0)
    if min_xy[0] < 2:
        dst_card[:, 0] += 2 - min_xy[0]
    if min_xy[1] < 2:
        dst_card[:, 1] += 2 - min_xy[1]
    if max_xy[0] > pw - 3:
        dst_card[:, 0] -= max_xy[0] - (pw - 3)
    if max_xy[1] > ph - 3:
        dst_card[:, 1] -= max_xy[1] - (ph - 3)

    H = cv2.getPerspectiveTransform(card_src, dst_card)
    warped = cv2.warpPerspective(src_img, H, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask_src = np.full(src_img.shape[:2], 255, dtype=np.uint8)
    mask = cv2.warpPerspective(mask_src, H, (pw, ph), flags=cv2.INTER_LINEAR)

    # Drop shadow under card
    if rng.random() < 0.7:
        dx, dy = int(rng.uniform(-8, 8)), int(rng.uniform(2, 10))
        shadow = cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]), (pw, ph))
        shadow = cv2.GaussianBlur(shadow, (15, 15), 0).astype(np.float32) / 255.0
        bg = np.clip(bg.astype(np.float32) * (1 - shadow[:, :, None] * rng.uniform(0.2, 0.55)), 0, 255).astype(np.uint8)

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    comp = (warped.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
    comp = _add_sleeve_and_glare(comp, dst_card, rng)
    if rng.random() < 0.35:
        comp = cv2.GaussianBlur(comp, (3, 3), rng.uniform(0.3, 1.0))

    canvas, quad = _to_target(comp, dst_card)
    return canvas, quad, 1.0


def augment_real(rgb: np.ndarray, corners: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """Augments a real binder photo with known confident corners (flips, affine tilt, crop, color/glare jitter)."""
    h, w = rgb.shape[:2]
    pts = corners.copy().astype(np.float32)
    img = rgb
    if rng.random() < 0.5:
        img = img[:, ::-1]
        pts[:, 0] = (w - 1) - pts[:, 0]
    if rng.random() < 0.5:
        img = img[::-1, :]
        pts[:, 1] = (h - 1) - pts[:, 1]
    # Mild rotation / scale so real binder photos cover varied hand-held angles
    if rng.random() < 0.7:
        ang = float(rng.uniform(-18.0, 18.0))
        scale = float(rng.uniform(0.90, 1.08))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, scale).astype(np.float32)
        rot_pts = (pts @ M[:, :2].T) + M[:, 2]
        if (rot_pts[:, 0].min() >= 2 and rot_pts[:, 0].max() <= w - 3
                and rot_pts[:, 1].min() >= 2 and rot_pts[:, 1].max() <= h - 3):
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            pts = rot_pts
    min_x, min_y = pts.min(axis=0)
    max_x, max_y = pts.max(axis=0)
    x0 = int(rng.uniform(0, max(1, min_x * 0.9)))
    y0 = int(rng.uniform(0, max(1, min_y * 0.9)))
    x1 = int(rng.uniform(min(w, max_x + (w - max_x) * 0.1), w))
    y1 = int(rng.uniform(min(h, max_y + (h - max_y) * 0.1), h))
    if x1 - x0 > 64 and y1 - y0 > 64:
        img = img[y0:y1, x0:x1]
        pts = pts - np.array([x0, y0], dtype=np.float32)
    # Mild white-balance & exposure jitter
    if rng.random() < 0.6:
        gain = rng.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
        bias = rng.uniform(-12.0, 12.0, size=(1, 1, 3)).astype(np.float32)
        img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    img = _add_sleeve_and_glare(img, pts, rng) if rng.random() < 0.5 else img.copy()
    canvas, quad = _to_target(img, pts)
    return canvas, quad, 1.0


class CropDataset(Dataset):
    def __init__(self, scans: list[np.ndarray], real: list[tuple[np.ndarray, np.ndarray]], length: int = 8000, seed: int = 0,
                 real_frac: float = 0.23):
        self.real_frac = real_frac
        self.scans = scans
        self.real = real
        self.length = length
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + idx + random.randint(0, 1_000_000))
        r = rng.random()
        if r < 0.12:
            img, quad, has = make_synthetic(self.scans, rng, negative=True)
        elif r < 0.12 + self.real_frac and self.real:
            rgb, corners = self.real[int(rng.integers(0, len(self.real)))]
            img, quad, has = augment_real(rgb, corners, rng)
        else:
            img, quad, has = make_synthetic(self.scans, rng, negative=False)
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(quad), torch.tensor(has, dtype=torch.float32)


def wing_loss(pred: torch.Tensor, target: torch.Tensor, w: float = 0.04, eps: float = 0.01) -> torch.Tensor:
    """Wing loss on normalised [0, 1] corner coordinates: amplifies sub-pixel 1-4px gradients vs SmoothL1."""
    diff = (pred - target).abs()
    c = w - w * math.log(1.0 + w / eps)
    return torch.where(diff < w, w * torch.log1p(diff / eps), diff - c)


def inward_corner_weights(pred: torch.Tensor, target: torch.Tensor, inward_weight: float = 2.5) -> torch.Tensor:
    """Penalizes predicting a corner *inside* the true card quad harder than predicting slightly outside,
    preventing corner clipping while preserving exact outer-edge convergence."""
    if inward_weight <= 1.0:
        return torch.ones_like(pred)
    p = pred.view(-1, 4, 2)
    t = target.view(-1, 4, 2)
    centre = t.mean(dim=1, keepdim=True)
    outward = t - centre
    # Negative dot((pred - target), outward) means pred moved inward toward the card centre.
    inward = ((p - t) * outward).sum(dim=-1, keepdim=True) < 0.0
    w = torch.where(inward, torch.full_like(p, inward_weight), torch.ones_like(p))
    return w.view_as(pred)


def quad_geom_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Geometric regulariser enforcing card aspect ratio (86/59) and opposite-side length consistency."""
    pts = pred.view(-1, 4, 2)
    edges = torch.roll(pts, -1, dims=1) - pts
    lens = torch.linalg.norm(edges + 1e-6, dim=-1)  # (B, 4)
    side_a = 0.5 * (lens[:, 0] + lens[:, 2])
    side_b = 0.5 * (lens[:, 1] + lens[:, 3])
    ratio = torch.maximum(side_a, side_b) / (torch.minimum(side_a, side_b) + 1e-4)
    ratio_err = (ratio - CARD_RATIO).abs() / CARD_RATIO
    skew = ((lens[:, 0] - lens[:, 2]).abs() / (side_a + 1e-4) + (lens[:, 1] - lens[:, 3]).abs() / (side_b + 1e-4))
    per = ratio_err + 0.5 * skew
    return (per * mask).sum() / (mask.sum() + 1e-6)


def dsnt_js_loss(prob: torch.Tensor, target_coords: torch.Tensor, grid_x: torch.Tensor, grid_y: torch.Tensor,
                 mask: torch.Tensor, sigma_cells: float = 1.5) -> torch.Tensor:
    """Jensen-Shannon divergence keeping DSNT corner probability maps tight & unimodal around each true corner."""
    b, k, gh, gw = prob.shape
    pts = target_coords.view(b, k, 2)
    sx, sy = sigma_cells / gw, sigma_cells / gh
    dx = (grid_x - pts[:, :, 0:1, None]) / sx
    dy = (grid_y - pts[:, :, 1:2, None]) / sy
    gt = torch.exp(-0.5 * (dx * dx + dy * dy))
    gt = gt / (gt.sum(dim=(2, 3), keepdim=True) + 1e-8)
    p = prob.clamp_min(1e-7)
    q = gt.clamp_min(1e-7)
    m = 0.5 * (p + q)
    js = 0.5 * ((p * (p.log() - m.log())).sum(dim=(2, 3)) + (q * (q.log() - m.log())).sum(dim=(2, 3)))
    return (js.mean(dim=1) * mask).sum() / (mask.sum() + 1e-6)


class CornerNet(nn.Module):
    """Multi-scale FPN + spatial soft-argmax (DSNT) 4-corner detector on MobileNet/RepViT features.

    Fuses stride-8 (or optional stride-4) spatial detail with upsampled stride-32 semantic features so corner
    localisation stays sharp even on angled, sleeved, or dark-backed cards while keeping the exact
    (1, 3, 256, 256) -> (1, 9) ONNX contract.
    """

    def __init__(self, arch: str = ARCH, stride4: bool = False):
        super().__init__()
        self.stride4 = stride4
        out_indices = (1, 2, 4) if stride4 else (2, 4)
        self.backbone = timm.create_model(arch, pretrained=True, features_only=True, out_indices=out_indices)
        with torch.no_grad():
            feats = self.backbone(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
        if stride4:
            f_hi, f8, f32 = feats
            c_hi, c8, c32 = f_hi.shape[1], f8.shape[1], f32.shape[1]
            gh, gw = f_hi.shape[2], f_hi.shape[3]
            self.hi_proj = nn.Sequential(nn.Conv2d(c_hi, 64, 1, bias=False), nn.BatchNorm2d(64), nn.Hardswish())
            self.lat8_to_hi = nn.Sequential(nn.Conv2d(96, 64, 1, bias=False), nn.BatchNorm2d(64), nn.Hardswish())
            head_in = 64
        else:
            f8, f32 = feats
            c8, c32 = f8.shape[1], f32.shape[1]
            gh, gw = f8.shape[2], f8.shape[3]
            head_in = 96
        self.top_proj = nn.Sequential(nn.Conv2d(c32, 96, 1, bias=False), nn.BatchNorm2d(96), nn.Hardswish())
        self.lat_proj = nn.Sequential(nn.Conv2d(c8, 96, 1, bias=False), nn.BatchNorm2d(96), nn.Hardswish())
        self.corner_head = nn.Sequential(
            nn.Conv2d(head_in, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.Hardswish(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.Hardswish(),
            nn.Conv2d(64, 4, 1),
        )
        self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(c32, 1))
        xs = torch.linspace(0.5 / gw, 1.0 - 0.5 / gw, gw).view(1, 1, 1, gw)
        ys = torch.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh).view(1, 1, gh, 1)
        self.register_buffer("grid_x", xs)
        self.register_buffer("grid_y", ys)

    def forward_with_prob(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        if self.stride4:
            f_hi, f8, f32 = feats
        else:
            f8, f32 = feats
            f_hi = None
        up = nn.functional.interpolate(self.top_proj(f32), size=f8.shape[2:], mode="bilinear", align_corners=False)
        fused = up + self.lat_proj(f8)
        if f_hi is not None:
            fused = self.hi_proj(f_hi) + nn.functional.interpolate(
                self.lat8_to_hi(fused), size=f_hi.shape[2:], mode="bilinear", align_corners=False
            )
        hm = self.corner_head(fused)  # (B, 4, gh, gw)
        b, k, gh, gw = hm.shape
        prob = torch.softmax(hm.view(b, k, -1), dim=-1).view(b, k, gh, gw)
        cx = (prob * self.grid_x).sum(dim=(2, 3))
        cy = (prob * self.grid_y).sum(dim=(2, 3))
        coords = torch.stack([cx, cy], dim=-1).view(b, 8)
        logit = self.cls_head(f32)
        return torch.cat([coords, logit], dim=1), prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns (B, 9): first 8 are corner coords (x0, y0, ..., x3, y3) in [0, 1], 9th is has_card logit.
        return self.forward_with_prob(x)[0]


def load_data(data_dir: Path, cache: Path | None, back_scans: int = 0, scan_dir: Path | None = None,
              bootstrap_model: Path | None = None, bootstrap_support: float = 0.80,
              ) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    scan_paths = sorted((scan_dir or data_dir / "numread" / "scans").glob("*.webp"))
    rng = random.Random(0)
    rng.shuffle(scan_paths)
    scans = []
    for p in scan_paths[:1500]:
        im = Image.open(p).convert("RGB")
        im.thumbnail(SCAN_THUMB)
        scans.append(np.asarray(im))

    boot_sess = None
    if bootstrap_model is not None and bootstrap_model.exists():
        from app import onnxrun
        from app.cardcrop import ML_MIN_PROB, _valid_ml_quad
        from tools.eval_crop import edge_support, gradient, predict
        boot_sess = onnxrun.session(bootstrap_model, 4)

    train_real, val_real, backs = [], [], []
    boot_added = 0
    for rec in label_photos(data_dir, cache):
        if fold(rec["copy"]) == EVAL_FOLD:
            continue
        if rec["corners"] is None:
            if boot_sess is not None and fold(rec["copy"]) != VAL_FOLD:
                rgb = decode_small(rec)
                pts, prob, _, _, _ = predict(boot_sess, rgb)
                q = _valid_ml_quad(pts, rgb.shape[1], rgb.shape[0]) if prob >= ML_MIN_PROB else None
                if q is not None and edge_support(gradient(rgb), q) >= bootstrap_support:
                    train_real.append((rgb, q))
                    boot_added += 1
            continue
        item = (decode_small(rec), rec["corners"])
        if fold(rec["copy"]) == VAL_FOLD:
            val_real.append(item)
        else:
            train_real.append(item)
            if rec["side"] == "back":
                backs.append(item)
    if boot_added:
        print(f"Bootstrapped {boot_added} hard photos (edge_support >= {bootstrap_support:.2f})", flush=True)
    rng.shuffle(backs)
    scans += [flatten(rgb, canonical_quad(c)) for rgb, c in backs[:back_scans]]
    rng.shuffle(train_real)
    return scans, train_real, val_real


@torch.no_grad()
def evaluate(model: nn.Module, val_real: list[tuple[np.ndarray, np.ndarray]], dev: torch.device) -> tuple[float, float]:
    model.eval()
    errs, probs = [], []
    is_cuda = dev.type == "cuda"
    for rgb, corners in val_real:
        canvas, scale, px, py = letterbox(rgb, IMG_SIZE)
        arr = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        x = torch.from_numpy(arr).to(dev)
        if is_cuda:
            x = x.to(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=is_cuda):
            out = model(x)
        pred_vec = out.float().cpu().numpy()[0]
        pred = pred_vec[:8].reshape(4, 2) * IMG_SIZE
        true = canonical_quad(corners * scale + np.array([px, py], dtype=np.float32))
        errs.append(np.linalg.norm(pred - true, axis=1).mean())
        probs.append(1 / (1 + math.exp(-float(pred_vec[8]))))
    return float(np.mean(errs)), float(np.min(probs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("models/cardcrop.onnx"))
    ap.add_argument("--arch", default=ARCH, help="timm backbone (e.g. mobilenetv3_small_100.lamb_in1k, mobilenetv4_conv_small.e2400_r224_in1k)")
    ap.add_argument("--stride4", action="store_true", help="add stride-4 (64x64) FPN tap for finer sub-pixel corners")
    ap.add_argument("--loss", choices=("wing", "smooth_l1"), default="wing")
    ap.add_argument("--hm-weight", type=float, default=1.5, help="DSNT Gaussian JS heatmap regularisation weight")
    ap.add_argument("--geom-weight", type=float, default=0.4, help="card aspect-ratio & opposite-edge geometry loss weight")
    ap.add_argument("--inward-weight", type=float, default=2.5, help="extra penalty when a predicted corner clips inside the true card")
    ap.add_argument("--ema", type=float, default=0.995, help="EMA decay for smoother corner weights (0 to disable)")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--cache", type=Path, help="keep the classical labels here between runs")
    ap.add_argument("--scans", type=Path, help="official scans folder (default <data>/numread/scans)")
    ap.add_argument("--back-scans", type=int, default=0, help="straightened real card backs added to the scans")
    ap.add_argument("--bootstrap-model", type=Path, help="ONNX cropper to pseudo-label high-edge-support hard photos")
    ap.add_argument("--bootstrap-support", type=float, default=0.80, help="minimum edge_support to accept pseudo-labels")
    ap.add_argument("--real-frac", type=float, default=0.23, help="share of each epoch drawn from real photos")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"Loading scans & real card outlines on {dev}...", flush=True)
    scans, train_real, val_real = load_data(
        args.data.expanduser(), args.cache, args.back_scans, args.scans,
        args.bootstrap_model.expanduser() if args.bootstrap_model else None, args.bootstrap_support,
    )
    print(f"Loaded {len(scans)} scans, {len(train_real)} train real, {len(val_real)} val real", flush=True)

    model = CornerNet(arch=args.arch, stride4=args.stride4).to(dev)
    if is_cuda:
        model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval() if args.ema > 0 else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, fused=is_cuda)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.SmoothL1Loss(beta=0.02, reduction="none")

    workers = args.workers
    best_err, best_state = 1e9, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ds = CropDataset(scans, train_real, length=args.samples, seed=ep, real_frac=args.real_frac)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=workers, pin_memory=is_cuda)
        model.train()
        tot_loss = torch.zeros((), device=dev)
        for x, q, has in dl:
            x = x.to(dev, non_blocking=is_cuda)
            if is_cuda:
                x = x.to(memory_format=torch.channels_last)
            q, has = q.to(dev, non_blocking=is_cuda), has.to(dev, non_blocking=is_cuda)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=is_cuda):
                out, prob = model.forward_with_prob(x)
            out_f = out.float()
            loss_cls = bce(out_f[:, 8], has)
            mask = has.unsqueeze(1)
            per_pt = wing_loss(out_f[:, :8], q) if args.loss == "wing" else l1(out_f[:, :8], q)
            per_pt = per_pt * inward_corner_weights(out_f[:, :8], q, args.inward_weight)
            loss_pts = (per_pt * mask).sum() / (mask.sum() * 8.0 + 1e-6)
            loss = loss_cls + 25.0 * loss_pts
            if args.hm_weight > 0:
                loss = loss + args.hm_weight * dsnt_js_loss(prob.float(), q, model.grid_x, model.grid_y, has)
            if args.geom_weight > 0:
                loss = loss + args.geom_weight * quad_geom_loss(out_f[:, :8], has)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for ep_p, sp_p in zip(ema.parameters(), model.parameters()):
                        ep_p.lerp_(sp_p, 1.0 - args.ema)
                    for ep_b, sp_b in zip(ema.buffers(), model.buffers()):
                        ep_b.copy_(sp_b)
            tot_loss += loss.detach()
        sched.step()
        eval_m = ema if ema is not None else model
        err, min_p = evaluate(eval_m, val_real, dev)
        if err < best_err:
            best_err = err
            best_state = {k: v.cpu().clone() for k, v in eval_m.state_dict().items()}
        avg_loss = float(tot_loss.item()) / len(dl)
        print(f"epoch {ep:2d}/{args.epochs} | loss {avg_loss:.4f} | val corner err {err:.2f}px/256 | "
              f"min_p {min_p:.3f} | {time.time() - t0:.0f}s", flush=True)

    model.load_state_dict(best_state)
    model.cpu().eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, IMG_SIZE, IMG_SIZE), str(args.out),
                      input_names=["image"], output_names=["corners"], opset_version=17, dynamo=False)
    print(f"Exported {args.out} ({args.out.stat().st_size / 1e6:.2f} MB), best val err {best_err:.2f}px/256")


if __name__ == "__main__":
    main()
