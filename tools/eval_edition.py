"""Scores the 1st Edition classifier on the binder's front photos, and picks its fast-path thresholds.

    # 1. Edition crops of every binder front whose photo is a straightened card (the model only sees those live)
    python tools/eval_edition.py build iris.db photos/ real.npz
    # 2. A shipped model with its thresholds (add --skip real_old.npz to also score the photos it never trained on)
    python tools/eval_edition.py score models/edition.onnx real.npz --meta models/edition.json
    # 3. Thresholds on held-out probabilities (train_edition.py --folds writes <name>_oof.npz): widest fast path whose
    #    wrong sure calls stay within --budget
    python tools/eval_edition.py calibrate folds_oof.npz --budget 0

A sure call is p >= hi_prob (1st Edition) or p <= lo_prob (Unlimited): editionread answers it without the OCR.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cardcrop import CARD_RATIO, CROP_MARGIN
from app.editionread import edition_crop_array

STRAIGHT_RATIO = (CARD_RATIO + 2 * CROP_MARGIN) / (1 + 2 * CROP_MARGIN)


def build(db_path: Path, photos: Path, out: Path) -> None:
    from PIL import Image

    db = sqlite3.connect(db_path)
    rows = db.execute(
        "select c.front_photo, c.edition, coalesce(k.name, c.number) from copies c "
        "left join cards k on k.list_id = c.list_id and k.number = c.number "
        "where c.front_photo is not null and c.edition in ('first', 'unlimited') order by c.id"
    ).fetchall()
    imgs, labels, cards, names = [], [], [], []
    missing = uncropped = 0
    for photo, ed, card in rows:
        p = photos / photo
        if not p.exists():
            missing += 1
            continue
        im = Image.open(p).convert("RGB")
        if abs(im.height / im.width - STRAIGHT_RATIO) > 0.01:
            uncropped += 1  # no card outline found: live, the model never sees these
            continue
        imgs.append(np.clip(edition_crop_array(im).transpose(1, 2, 0).round(), 0, 255).astype(np.uint8))
        labels.append(1 if ed == "first" else 0)
        cards.append(card)
        names.append(photo)
    np.savez_compressed(out, imgs=np.stack(imgs), labels=np.array(labels, np.uint8), cards=np.array(cards),
                        photos=np.array(names))
    print(f"{len(imgs)} crops ({sum(labels)} 1E) -> {out}; skipped {missing} missing, {uncropped} not straightened")


def report(probs: np.ndarray, labels: np.ndarray, hi: float, lo: float) -> dict:
    pos = labels > 0.5
    sure = (probs >= hi) | (probs <= lo)
    wrong_hi = int(((probs >= hi) & ~pos).sum())
    wrong_lo = int(((probs <= lo) & pos).sum())
    return {
        "photos": int(len(probs)), "acc": round(float(((probs >= 0.5) == pos).mean()), 4),
        "errors_at_0.5": int(((probs >= 0.5) != pos).sum()), "hi": hi, "lo": lo,
        "fast": int(sure.sum()), "fast_share": round(float(sure.mean()), 4),
        "fast_1e": int((probs >= hi).sum()), "fast_ue": int((probs <= lo).sum()),
        "wrong_sure": wrong_hi + wrong_lo, "fp": wrong_hi, "fn": wrong_lo,
    }


def calibrate(probs: np.ndarray, labels: np.ndarray, budget: int, margin: float) -> tuple[float, float]:
    """The (hi, lo) with the most sure calls whose wrong ones number at most budget; each threshold sits margin past
    the nearest wrong side's probability it must exclude, so it isn't fitted exactly onto this set."""
    pos = labels > 0.5
    neg_p = np.sort(probs[~pos])[::-1]  # wrong if >= hi
    pos_p = np.sort(probs[pos])  # wrong if <= lo
    best = None
    for k_hi in range(budget + 1):
        hi = min(0.999, float(neg_p[k_hi]) + margin) if k_hi < len(neg_p) else 0.5
        k_lo = budget - k_hi
        lo = max(0.001, float(pos_p[k_lo]) - margin) if k_lo < len(pos_p) else 0.5
        hi, lo = max(hi, 0.5), min(lo, 0.5)
        r = report(probs, labels, round(hi, 4), round(lo, 4))
        if r["wrong_sure"] <= budget and (best is None or r["fast"] > best["fast"]):
            best = r
    return best["hi"], best["lo"]


def onnx_probs(model: Path, imgs: np.ndarray) -> np.ndarray:
    from app import onnxrun

    sess = onnxrun.session(model, 4)
    x = imgs.transpose(0, 3, 1, 2).astype(np.float32)
    logits = np.concatenate([sess.run(None, {"bands": x[i:i + 128]})[0] for i in range(0, len(x), 128)])
    return 1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -20, 20)))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("db", type=Path)
    b.add_argument("photos", type=Path)
    b.add_argument("out", type=Path)
    s = sub.add_parser("score")
    s.add_argument("model", type=Path)
    s.add_argument("real", type=Path)
    s.add_argument("--meta", type=Path, help="edition.json with hi_prob / lo_prob")
    s.add_argument("--skip", type=Path, help="npz of photos the model trained on: also report the rest alone")
    s.add_argument("--save", type=Path, help="write the probabilities here (npz: probs, labels, photos, cards)")
    c = sub.add_parser("calibrate")
    c.add_argument("oof", type=Path, help="npz with probs, labels")
    c.add_argument("--budget", type=int, default=0, help="most wrong sure calls allowed")
    c.add_argument("--margin", type=float, default=0.01)
    args = ap.parse_args()

    if args.cmd == "build":
        build(args.db, args.photos, args.out)
        return
    if args.cmd == "calibrate":
        d = np.load(args.oof)
        probs, labels = d["probs"].astype(np.float64), d["labels"].astype(np.float64)
        hi, lo = calibrate(probs, labels, args.budget, args.margin)
        print(json.dumps(report(probs, labels, hi, lo)))
        for h, l in ((0.995, 0.005), (0.98, 0.02), (0.955, 0.025), (0.95, 0.05), (0.9, 0.1)):
            print("  fixed", json.dumps(report(probs, labels, h, l)))
        return

    d = np.load(args.real)
    labels = d["labels"].astype(np.float64)
    probs = onnx_probs(args.model, d["imgs"])
    from app import editionread, onnxrun

    meta = (onnxrun.thresholds(args.meta, hi_prob=editionread.DEFAULT_HI, lo_prob=editionread.DEFAULT_LO)
            if args.meta else {"hi_prob": editionread.DEFAULT_HI, "lo_prob": editionread.DEFAULT_LO})
    print("all:", json.dumps(report(probs, labels, meta["hi_prob"], meta["lo_prob"])))
    if args.skip:
        seen = set(np.load(args.skip)["photos"].tolist())
        keep = np.array([p not in seen for p in d["photos"].tolist()])
        print("unseen:", json.dumps(report(probs[keep], labels[keep], meta["hi_prob"], meta["lo_prob"])))
    if args.save:
        np.savez(args.save, probs=probs, labels=labels, photos=d["photos"], cards=d["cards"])


if __name__ == "__main__":
    main()
