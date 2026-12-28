"""Scores corner models (models/cardcrop.onnx or a candidate) on the binder's own photos, fronts and backs apart.

Two kinds of photo, as tools/train_crop.py labels them (the classical detector alone):
- confident: the classical outline was found. Only the held-out copies (train_crop's fold 0) are scored, against that
  outline: mean corner error in pixels of the model's 256px input, the share within 3px, and the share the app would
  accept (has-card probability and the geometric checks in app.cardcrop._valid_ml_quad).
- hard: no classical outline, so the app falls back to the model (every such photo; none is ever trained on). There is
  no label, so the score is how many the app accepts, and how many of those have their sides on real edges ("edge
  support": the share of points along the four sides where the strongest nearby image gradient sits on the side).

    uv run python tools/eval_crop.py ~/iris-train/live models/cardcrop.onnx candidate.onnx --cache labels.pkl
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_crop import (EVAL_FOLD, IMG_SIZE, MEAN, STD, canonical_quad, decode_small, fold,
                              label_photos, letterbox)
from app.cardcrop import ML_MIN_PROB, _valid_ml_quad
from app import onnxrun

GOOD_PX = 3.0
SUPPORTED = 0.75


def predict(session, rgb: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    """(corners in rgb's pixels, has-card probability, scale, pad_x, pad_y)."""
    canvas, scale, px, py = letterbox(rgb, IMG_SIZE)
    x = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    out = session.run(None, {"image": np.ascontiguousarray(x, dtype=np.float32)})[0][0]
    prob = 1.0 / (1.0 + float(np.exp(-np.clip(out[8], -20, 20))))
    pts = (out[:8].reshape(4, 2) * IMG_SIZE - np.array([px, py], dtype=np.float32)) / scale
    h, w = rgb.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts, prob, scale, px, py


def edge_support(grad: np.ndarray, quad: np.ndarray) -> float:
    q = canonical_quad(quad)
    lengths = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    short = float(lengths.min())
    offsets = np.arange(-0.025 * short, 0.025 * short + 0.01, 0.5, dtype=np.float32)
    tol = max(1.5, 0.007 * short)
    centre = q.mean(axis=0)
    t = np.linspace(0.1, 0.9, 30)
    hits = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        n = np.array([-d[1], d[0]], dtype=np.float32)
        if np.dot((a + b) / 2 - centre, n) < 0:
            n = -n
        pts = (a + np.outer(t, b - a))[:, None, :] + offsets[None, :, None] * n
        prof = cv2.remap(grad, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        hits.append(np.abs(offsets[prof.argmax(axis=1)]) <= tol)
    return float(np.concatenate(hits).mean())


def gradient(rgb: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def score(session, recs: list[dict]) -> dict:
    out = {}
    for side in ("front", "back"):
        conf = [r for r in recs if r["side"] == side and r["corners"] is not None and fold(r["copy"]) == EVAL_FOLD]
        hard = [r for r in recs if r["side"] == side and r["corners"] is None]
        errs, acc = [], 0
        for r in conf:
            rgb = decode_small(r)
            pts, prob, scale, _, _ = predict(session, rgb)
            errs.append(float(np.linalg.norm((canonical_quad(pts) - canonical_quad(r["corners"])) * scale, axis=1).mean()))
            acc += prob >= ML_MIN_PROB and _valid_ml_quad(pts, rgb.shape[1], rgb.shape[0]) is not None
        h_acc, supports = 0, []
        for r in hard:
            rgb = decode_small(r)
            pts, prob, _, _, _ = predict(session, rgb)
            q = _valid_ml_quad(pts, rgb.shape[1], rgb.shape[0]) if prob >= ML_MIN_PROB else None
            if q is not None:
                h_acc += 1
                supports.append(edge_support(gradient(rgb), q))
        e = np.array(errs) if errs else np.zeros(1)
        out[side] = {
            "confident_n": len(conf), "err_mean": float(e.mean()), "err_median": float(np.median(e)),
            "within_3px": float((e <= GOOD_PX).mean()), "confident_accepted": acc / max(1, len(conf)),
            "hard_n": len(hard), "hard_accepted": h_acc / max(1, len(hard)),
            "hard_support": float(np.mean(supports)) if supports else 0.0,
            "hard_good": sum(s >= SUPPORTED for s in supports) / max(1, len(hard)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()
    recs = label_photos(args.data.expanduser(), args.cache)
    # How well the classical outlines themselves sit on edges, as a yardstick for the hard photos' support.
    for side in ("front", "back"):
        cal = [edge_support(gradient(decode_small(r)), r["corners"]) for r in recs
               if r["side"] == side and r["corners"] is not None and fold(r["copy"]) == EVAL_FOLD]
        print(f"classical {side}: edge support {np.mean(cal):.3f}, >= {SUPPORTED}: {np.mean(np.array(cal) >= SUPPORTED):.1%}")
    for path in args.models:
        res = score(onnxrun.session(path, 4), recs)
        print(path)
        for side, m in res.items():
            print(f"  {side:5} confident n={m['confident_n']:4d}  err {m['err_mean']:.2f}px (median {m['err_median']:.2f})"
                  f"  <=3px {m['within_3px']:.1%}  accepted {m['confident_accepted']:.1%}"
                  f" | hard n={m['hard_n']:4d}  accepted {m['hard_accepted']:.1%}  support {m['hard_support']:.3f}"
                  f"  good {m['hard_good']:.1%}")


if __name__ == "__main__":
    main()
