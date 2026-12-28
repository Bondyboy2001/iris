"""Standalone zero-database inference wrapper for the Iris Yu-Gi-Oh! Vision ONNX suite.

Runs all 5 ONNX models (`cardcrop`, `numread`, `art`, `rarity`, `edition`)
with only `onnxruntime`, `numpy`, `pillow`, and `opencv-python-headless`.

    from iris_vision import IrisScanner
    scanner = IrisScanner("models")
    result = scanner.scan("front.jpg")
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ALPHABET = "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CARD_RATIO = 86 / 59
CROP_MARGIN = 0.055
ML_SIZE = 256
ML_MIN_PROB = 0.7
RATIO_SLACK = 0.22
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SIDE = 224
RARITY_REGIONS = (
    (0.06, 0.04, 0.82, 0.115),
    (0.12, 0.18, 0.88, 0.71),
    (0.0, 0.0, 1.0, 1.0),
    (0.06, 0.11, 0.94, 0.20),
)
ART_REGION = (0.12, 0.18, 0.88, 0.71)
ART_INNER_REGION = (0.17, 0.22, 0.83, 0.67)

NUM_H, NUM_W = 96, 224
NUM_REGION = (0.38, 0.56, 1.0, 0.86)
NUM_REGION_SIZE = (180, 256)
NUM_BAND = (0.58, 0.64, 0.98, 0.79)
PENDULUM_REGION = (0.0, 0.76, 0.56, 1.0)
PENDULUM_BAND = (0.04, 0.835, 0.44, 0.955)

ED_W, ED_H_HALF = 192, 48
ED_UPPER = (0.04, 0.64, 0.52, 0.78)
ED_LOWER = (0.04, 0.885, 0.54, 0.985)


def _l2(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)).astype(np.float32, copy=False)


def _logadd(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= -1e29 else a + math.log1p(math.exp(b - a))


def _band_matrix(dy: float = 0.0, region=NUM_REGION, band=NUM_BAND) -> np.ndarray:
    rl, rt, rr, rb = region
    rh, rw = NUM_REGION_SIZE
    src = np.array([
        [(band[0] - rl) / (rr - rl) * rw, (band[1] + dy - rt) / (rb - rt) * rh],
        [(band[2] - rl) / (rr - rl) * rw, (band[1] + dy - rt) / (rb - rt) * rh],
        [(band[2] - rl) / (rr - rl) * rw, (band[3] + dy - rt) / (rb - rt) * rh],
        [(band[0] - rl) / (rr - rl) * rw, (band[3] + dy - rt) / (rb - rt) * rh],
    ], dtype=np.float32)
    dst = np.array([[0, 0], [NUM_W, 0], [NUM_W, NUM_H], [0, NUM_H]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


_MAT_STD = _band_matrix(0.0)
_MAT_UP = _band_matrix(-0.015)
_MAT_DN = _band_matrix(0.015)
_MAT_PEND = _band_matrix(0.0, PENDULUM_REGION, PENDULUM_BAND)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    q = pts[np.argsort(angles)]
    tl = int(np.argmin(q.sum(axis=1)))
    return np.roll(q, -tl, axis=0).astype(np.float32)


def _valid_quad(quad: np.ndarray, w: int, h: int) -> np.ndarray | None:
    q = _order_corners(quad)
    area = float(cv2.contourArea(q))
    if not (0.04 <= area / (w * h) <= 0.98):
        return None
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)
    if float(lengths.min()) < 24.0:
        return None
    side_a = float(lengths[0] + lengths[2]) / 2.0
    side_b = float(lengths[1] + lengths[3]) / 2.0
    ratio_err = abs(max(side_a, side_b) / min(side_a, side_b) - CARD_RATIO) / CARD_RATIO
    if ratio_err > RATIO_SLACK:
        return None
    return q


def _warp_quad_with_margin(rgb: np.ndarray, quad: np.ndarray, margin: float = CROP_MARGIN) -> Image.Image:
    q = _order_corners(quad)
    top_w = float(np.linalg.norm(q[1] - q[0]))
    bot_w = float(np.linalg.norm(q[2] - q[3]))
    left_h = float(np.linalg.norm(q[3] - q[0]))
    right_h = float(np.linalg.norm(q[2] - q[1]))
    cw = max(240, int(round(max(top_w, bot_w))))
    ch = max(340, int(round(cw * CARD_RATIO)))
    if left_h + right_h < top_w + bot_w:
        cw, ch = max(240, int(round(max(left_h, right_h)))), max(340, int(round(max(top_w, bot_w))))
    pad = int(round(cw * margin))
    out_w, out_h = cw + 2 * pad, ch + 2 * pad
    dst = np.array([[pad, pad], [pad + cw, pad], [pad + cw, pad + ch], [pad, pad + ch]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(q, dst)
    warped = cv2.warpPerspective(rgb, mat, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def _norm_crops(card: Image.Image, regions: tuple[tuple[float, float, float, float], ...]) -> np.ndarray:
    rgb = card.convert("RGB") if card.mode != "RGB" else card
    w, h = rgb.size
    batch = np.empty((len(regions), 3, SIDE, SIDE), dtype=np.float32)
    for i, (l, t, r, b) in enumerate(regions):
        crop = rgb.crop((round(l * w), round(t * h), round(r * w), round(b * h)))
        arr = np.asarray(crop.resize((SIDE, SIDE), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        batch[i] = ((arr - MEAN) / STD).transpose(2, 0, 1)
    return np.ascontiguousarray(batch)


def _ctc_beam_search(log_probs: np.ndarray, width: int = 8) -> list[tuple[str, float]]:
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -1e30)}
    for t in range(log_probs.shape[0]):
        row = log_probs[t]
        top_ids = np.argpartition(row, -min(6, len(row)))[-min(6, len(row)):]
        nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [-1e30, -1e30])
        p_blank = float(row[0])
        for prefix, (pb, pnb) in beams.items():
            tot = _logadd(pb, pnb)
            nxt[prefix][0] = _logadd(nxt[prefix][0], tot + p_blank)
            for cid in top_ids:
                cid = int(cid)
                if cid == 0:
                    continue
                p_c = float(row[cid])
                if prefix and prefix[-1] == cid:
                    nxt[prefix][1] = _logadd(nxt[prefix][1], pnb + p_c)
                    npref = prefix + (cid,)
                    nxt[npref][1] = _logadd(nxt[npref][1], pb + p_c)
                else:
                    npref = prefix + (cid,)
                    nxt[npref][1] = _logadd(nxt[npref][1], tot + p_c)
        ranked = sorted(nxt.items(), key=lambda kv: _logadd(*kv[1]), reverse=True)[:width]
        beams = {k: (v[0], v[1]) for k, v in ranked}
    out = [("".join(ALPHABET[i - 1] for i in k), _logadd(pb, pnb)) for k, (pb, pnb) in beams.items() if k]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def _foil_features(card: Image.Image) -> np.ndarray:
    rgb = card.convert("RGB") if card.mode != "RGB" else card
    w, h = rgb.size
    out: list[float] = []

    name = np.asarray(rgb.crop((round(0.06 * w), round(0.04 * h), round(0.82 * w), round(0.115 * h))).resize((160, 28)))
    nhsv = cv2.cvtColor(name, cv2.COLOR_RGB2HSV).astype(np.float32)
    nh, ns, nv = nhsv[..., 0], nhsv[..., 1], nhsv[..., 2]
    out.extend([
        float(((nh >= 14) & (nh <= 40) & (ns > 55) & (nv > 100)).mean()),
        float(((ns < 40) & (nv > 170)).mean()),
        float((nv < 65).mean()),
        float((nv > 210).mean()),
        float(ns.mean()) / 255.0, float(ns.std()) / 255.0,
        float(nv.mean()) / 255.0, float(nv.std()) / 255.0,
    ])

    art = np.asarray(rgb.crop((round(0.12 * w), round(0.18 * h), round(0.88 * w), round(0.71 * h))).resize((160, 160)))
    ag = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ahsv = cv2.cvtColor(art, cv2.COLOR_RGB2HSV).astype(np.float32)
    gx = cv2.Sobel(ag, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ag, cv2.CV_32F, 0, 1, ksize=3)
    gd1, gd2 = (gx + gy) * 0.7071, (gx - gy) * 0.7071
    lap = cv2.Laplacian(ag, cv2.CV_32F)
    ang, mag = np.arctan2(gy, gx), np.hypot(gx, gy)
    diag = (np.abs(np.abs(ang) - np.pi / 4) < 0.25) | (np.abs(np.abs(ang) - 3 * np.pi / 4) < 0.25)
    axis = (np.abs(ang) < 0.25) | (np.abs(np.abs(ang) - np.pi / 2) < 0.25) | (np.abs(np.abs(ang) - np.pi) < 0.25)
    diag_ratio = float(mag[diag].mean()) / (float(mag[axis].mean()) + 1e-4) if diag.any() and axis.any() else 1.0
    out.extend([
        diag_ratio,
        float(np.abs(gd1).mean()) / (float(np.abs(gd2).mean()) + 1e-4),
        float(np.abs(lap).mean()) / 255.0, float(lap.std()) / 255.0,
        float(np.percentile(mag, 90)) / 255.0, float(np.percentile(mag, 98)) / 255.0,
        float(ahsv[..., 1].mean()) / 255.0, float(ahsv[..., 1].std()) / 255.0,
        float(ahsv[..., 2].mean()) / 255.0, float(ahsv[..., 2].std()) / 255.0,
        float((ahsv[..., 1] < 35).mean()),
        float((ahsv[..., 2] > 235).mean()),
    ])

    stars = np.asarray(rgb.crop((round(0.08 * w), round(0.115 * h), round(0.92 * w), round(0.185 * h))).resize((160, 24)))
    sg = cv2.cvtColor(stars, cv2.COLOR_RGB2GRAY).astype(np.float32)
    shsv = cv2.cvtColor(stars, cv2.COLOR_RGB2HSV).astype(np.float32)
    slap = cv2.Laplacian(sg, cv2.CV_32F)
    out.extend([
        float(np.abs(slap).mean()) / 255.0, float(slap.std()) / 255.0,
        float(shsv[..., 1].mean()) / 255.0, float(shsv[..., 2].mean()) / 255.0,
        float((shsv[..., 2] > 220).mean()),
    ])

    border = np.asarray(rgb.crop((round(0.06 * w), round(0.02 * h), round(0.94 * w), round(0.055 * h))).resize((120, 16)))
    bhsv = cv2.cvtColor(border, cv2.COLOR_RGB2HSV).astype(np.float32)
    out.extend([
        float(((bhsv[..., 0] >= 14) & (bhsv[..., 0] <= 40) & (bhsv[..., 1] > 60)).mean()),
        float(bhsv[..., 1].mean()) / 255.0,
        float(bhsv[..., 2].mean()) / 255.0,
        float(bhsv[..., 2].std()) / 255.0,
    ])
    return _l2(np.array(out, dtype=np.float32))


def _fft_foil_features(card: Image.Image) -> np.ndarray:
    rgb = card.convert("RGB") if card.mode != "RGB" else card
    w, h = rgb.size
    art = np.asarray(rgb.crop((round(0.12 * w), round(0.18 * h), round(0.88 * w), round(0.71 * h))).resize((128, 128)))
    ag = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ag -= ag.mean()
    win = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(ag * win)))
    yy, xx = np.mgrid[-64:64, -64:64]
    rad, ang = np.hypot(xx, yy), np.arctan2(yy, xx)
    total = float(spec[rad >= 4].sum()) + 1e-6
    mid = (rad >= 8) & (rad < 28)
    high = (rad >= 28) & (rad < 58)
    diag = (np.abs(np.abs(ang) - np.pi / 4) < 0.22) | (np.abs(np.abs(ang) - 3 * np.pi / 4) < 0.22)
    d45, d135 = np.abs(ang - np.pi / 4) < 0.22, np.abs(ang + np.pi / 4) < 0.22
    axis = (np.abs(ang) < 0.22) | (np.abs(np.abs(ang) - np.pi / 2) < 0.22) | (np.abs(np.abs(ang) - np.pi) < 0.22)

    asat = cv2.cvtColor(art, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    asat -= asat.mean()
    sspec = np.abs(np.fft.fftshift(np.fft.fft2(asat * win)))
    stotal = float(sspec[rad >= 4].sum()) + 1e-6

    out = [
        float(spec[mid & diag].mean()) / (float(spec[mid & axis].mean()) + 1e-4),
        float(spec[high & diag].mean()) / (float(spec[high & axis].mean()) + 1e-4),
        float(spec[mid & d45].mean()) / (float(spec[mid & d135].mean()) + 1e-4),
        float(spec[mid].sum()) / total,
        float(spec[high].sum()) / total,
        float(spec[high & diag].sum()) / total,
        float(spec[high & axis].sum()) / total,
        float(np.percentile(spec[mid], 99)) / (float(spec[mid].mean()) + 1e-4),
        float(np.percentile(spec[high], 99)) / (float(spec[high].mean()) + 1e-4),
        float(sspec[mid].sum()) / stotal,
        float(sspec[high].sum()) / stotal,
        float(sspec[mid & diag].mean()) / (float(sspec[mid & axis].mean()) + 1e-4),
    ]
    return _l2(np.array(out, dtype=np.float32))


class IrisScanner:
    """Standalone ONNX inference wrapper for Iris Yu-Gi-Oh! card vision models."""

    def __init__(self, model_dir: str | Path, threads: int = 2):
        self.model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def _sess(name: str) -> ort.InferenceSession | None:
            p = self.model_dir / name
            return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) if p.exists() else None

        self.crop_sess = _sess("cardcrop-web.onnx")
        self.num_sess = _sess("numread.onnx")
        self.ed_sess = _sess("edition.onnx")
        self.art_sess = _sess("art.onnx")
        self.rar_sess = _sess("rarity.onnx")

        self.rar_head = json.loads((self.model_dir / "rarity.json").read_text()) if (self.model_dir / "rarity.json").exists() else None
        self.ed_meta = json.loads((self.model_dir / "edition.json").read_text()) if (self.model_dir / "edition.json").exists() else {"hi_prob": 0.85, "lo_prob": 0.15, "temp": 1.0}

        idx_path = self.model_dir / "artindex.npz"
        if idx_path.exists():
            z = np.load(idx_path, allow_pickle=False)
            vecs = z["vectors"].astype(np.float32)
            self.art_vectors = _l2(vecs)
            self.art_titles = [str(t) for t in z["titles"].tolist()]
        else:
            self.art_vectors = None
            self.art_titles = []

    def crop_card(self, img: Image.Image) -> Image.Image | None:
        if self.crop_sess is None:
            return None
        rgb = np.asarray(img.convert("RGB"))
        h, w = rgb.shape[:2]
        scale = ML_SIZE / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((ML_SIZE, ML_SIZE, 3), 114, dtype=np.uint8)
        px, py = (ML_SIZE - nw) // 2, (ML_SIZE - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        x = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.crop_sess.run(None, {"image": np.ascontiguousarray(x)})[0][0]
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(out[8])))))
        if prob < ML_MIN_PROB:
            return None
        pts = np.stack([(out[0:8:2] * ML_SIZE - px) / scale, (out[1:8:2] * ML_SIZE - py) / scale], axis=1)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        valid = _valid_quad(pts, w, h)
        return _warp_quad_with_margin(rgb, valid) if valid is not None else None

    def read_number(self, card: Image.Image) -> dict[str, Any]:
        if self.num_sess is None:
            return {"number": None, "score": None, "rotated": False}
        rgb = card.convert("RGB") if card.mode != "RGB" else card
        w, h = rgb.size

        def _reg(im: Image.Image, region: tuple[float, float, float, float]) -> np.ndarray:
            rl, rt, rr, rb = region
            iw, ih = im.size
            c = im.crop((round(rl * iw), round(rt * ih), round(rr * iw), round(rb * ih)))
            return np.asarray(c.resize((NUM_REGION_SIZE[1], NUM_REGION_SIZE[0]), Image.Resampling.LANCZOS), dtype=np.uint8)

        def _warp(reg: np.ndarray, mat: np.ndarray) -> np.ndarray:
            return cv2.warpPerspective(reg, mat, (NUM_W, NUM_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32).transpose(2, 0, 1)

        r0 = _reg(rgb, NUM_REGION)
        batch = np.stack([_warp(r0, _MAT_STD), _warp(r0, _MAT_UP), _warp(r0, _MAT_DN)], axis=0)
        lps = self.num_sess.run(None, {"bands": batch})[0]
        ens = np.logaddexp(np.logaddexp(lps[0], lps[1]), lps[2]) - math.log(3.0)
        m = ens.max(axis=-1, keepdims=True)
        ens = ens - (m + np.log(np.exp(ens - m).sum(axis=-1, keepdims=True)))
        best = _ctc_beam_search(ens, 8)
        text, score = best[0] if best else ("", -99.0)
        rotated = False

        looks_ok = lambda s: "-" in s and len(s) >= 5 and any(ch.isdigit() for ch in s)
        if not looks_ok(text):
            turned = rgb.rotate(180)
            extra = np.stack([
                _warp(_reg(turned, NUM_REGION), _MAT_STD),
                _warp(_reg(rgb, PENDULUM_REGION), _MAT_PEND),
                _warp(_reg(turned, PENDULUM_REGION), _MAT_PEND),
            ], axis=0)
            elps = self.num_sess.run(None, {"bands": extra})[0]
            for lp, rot in ((elps[0], True), (elps[1], False), (elps[2], True)):
                cand = _ctc_beam_search(lp, 8)
                if cand:
                    cs, csc = cand[0]
                    if (looks_ok(cs) and not looks_ok(text)) or (looks_ok(cs) == looks_ok(text) and csc > score):
                        text, score, rotated = cs, csc, rot
        return {"number": text or None, "score": round(float(score), 4) if text else None, "rotated": rotated}

    def search_art(self, card: Image.Image, top_k: int = 5) -> list[dict[str, Any]]:
        if self.art_sess is None or self.art_vectors is None:
            return []
        v1 = _l2(self.art_sess.run(None, {"crops": _norm_crops(card, (ART_REGION,))})[0][0])
        sims = self.art_vectors @ v1
        if float(sims.max()) < 0.78:
            v2 = _l2(self.art_sess.run(None, {"crops": _norm_crops(card, (ART_INNER_REGION,))})[0][0])
            sims2 = self.art_vectors @ _l2(v1 + v2)
            if float(sims2.max()) > float(sims.max()):
                sims = sims2
        order = np.argsort(-sims)[: max(top_k * 3, 16)]
        seen, out = set(), []
        for idx in order:
            t = self.art_titles[int(idx)]
            if t not in seen:
                seen.add(t)
                out.append({"title": t, "score": round(float(sims[int(idx)]), 4)})
                if len(out) >= top_k:
                    break
        return out

    def extract_rarity_features(self, card: Image.Image) -> np.ndarray | None:
        if self.rar_sess is None:
            return None
        embs = _l2(self.rar_sess.run(None, {"crops": _norm_crops(card, RARITY_REGIONS)})[0]).reshape(-1)
        return np.concatenate([embs, _foil_features(card), _fft_foil_features(card)], axis=0).astype(np.float32)

    def score_rarity_multi(self, cards: list[Image.Image], top_k: int = 5) -> list[dict[str, Any]]:
        if self.rar_head is None or not cards:
            return []
        feats = [f for c in cards if (f := self.extract_rarity_features(c)) is not None]
        if not feats:
            return []
        avg = np.mean(feats, axis=0)
        if len(feats) > 1 and (len(avg) - 41) % 16 == 0:
            cdim = (len(avg) - 41) // 4
            for i in range(4):
                avg[i * cdim : (i + 1) * cdim] = _l2(avg[i * cdim : (i + 1) * cdim])
            avg[4 * cdim : 4 * cdim + 29] = _l2(avg[4 * cdim : 4 * cdim + 29])
            avg[4 * cdim + 29 :] = _l2(avg[4 * cdim + 29 :])
        w = np.asarray(self.rar_head["weight"], dtype=np.float32)
        b = np.asarray(self.rar_head["bias"], dtype=np.float32)
        temp = max(0.05, float(self.rar_head.get("temperature", 1.0)))
        avg = avg[: w.shape[1]] if avg.shape[0] >= w.shape[1] else np.pad(avg, (0, w.shape[1] - avg.shape[0]))
        logits = (w @ avg + b) / temp
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        ranked = sorted(zip(self.rar_head["classes"], probs.tolist()), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"rarity": c, "probability": round(float(p), 4)} for c, p in ranked]

    def classify_edition(self, card: Image.Image) -> dict[str, Any]:
        if self.ed_sess is None:
            return {"edition": None, "score": None}
        rgb = card.convert("RGB") if card.mode != "RGB" else card
        w, h = rgb.size
        up = np.asarray(rgb.crop((round(ED_UPPER[0] * w), round(ED_UPPER[1] * h), round(ED_UPPER[2] * w), round(ED_UPPER[3] * h))).resize((ED_W, ED_H_HALF), Image.Resampling.LANCZOS), dtype=np.float32)
        lo = np.asarray(rgb.crop((round(ED_LOWER[0] * w), round(ED_LOWER[1] * h), round(ED_LOWER[2] * w), round(ED_LOWER[3] * h))).resize((ED_W, ED_H_HALF), Image.Resampling.LANCZOS), dtype=np.float32)
        stacked = np.concatenate([up, lo], axis=0).transpose(2, 0, 1)[None]
        raw_logit = float(self.ed_sess.run(None, {"bands": np.ascontiguousarray(stacked)})[0][0])
        logit = max(-20.0, min(20.0, raw_logit / max(0.05, float(self.ed_meta.get("temp", 1.0)))))
        p = 1.0 / (1.0 + math.exp(-logit))
        verdict = "first" if p >= self.ed_meta.get("hi_prob", 0.85) else ("unlimited" if p <= self.ed_meta.get("lo_prob", 0.15) else None)
        return {"edition": verdict, "score": round(p, 4)}

    def scan(
        self,
        front: str | Path | Image.Image,
        extra_fronts: list[str | Path | Image.Image] | None = None,
    ) -> dict[str, Any]:
        def _load(im: str | Path | Image.Image) -> Image.Image:
            return im if isinstance(im, Image.Image) else Image.open(im).convert("RGB")

        front_im = _load(front)
        cropped = self.crop_card(front_im)
        view = cropped or front_im
        num = self.read_number(view)
        upright = view.rotate(180) if num["rotated"] else view

        views = [upright]
        for ef in extra_fronts or ():
            ef_im = _load(ef)
            ef_crop = self.crop_card(ef_im) or ef_im
            views.append(ef_crop.rotate(180) if num["rotated"] else ef_crop)

        return {
            "cropped": cropped is not None,
            "number": num["number"],
            "number_score": num["score"],
            "rotated": num["rotated"],
            "art_top5": self.search_art(upright, top_k=5),
            "edition": self.classify_edition(upright),
            "rarity_top5": self.score_rarity_multi(views, top_k=5),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Iris ONNX Yu-Gi-Oh! card scanner")
    ap.add_argument("front", type=Path, help="Front card photo")
    ap.add_argument("--extra-fronts", type=Path, nargs="*", default=[], help="Additional tilted front photos for multi-frame rarity")
    ap.add_argument("--models", type=Path, default=Path("models"), help="Directory containing *.onnx and *.json/*.npz")
    args = ap.parse_args()

    scanner = IrisScanner(args.models)
    res = scanner.scan(args.front, extra_fronts=args.extra_fronts)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
