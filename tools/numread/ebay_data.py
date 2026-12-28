"""Extracts full-resolution RGB set-number regions from art-verified eBay photos (~/iris-train/rarity_ft/ebay_v2.json +
~/iris-train/ebay/) into ~/iris-train/numread/ebay_regions.npy and ebay_labels.json.

Each photo is straightened with card_or_area() (keeping only clean outlines, found[0] is not None), oriented upright
using the existing numread.onnx, and filtered to drop Pendulum / wrong-printing / blank bands without survivorship bias
against hard glare/sleeved cards.

    uv run python tools/numread/ebay_data.py ~/iris-train ~/iris-train/numread
"""

import argparse
import json
import sqlite3
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.cardcrop import card_or_area
from app.numread import ALPHABET, NumberModel, _warp_band, ctc_log_prob, beam_search
from app.photos import decode_photo
from data import printed, region_of_card

_MODEL: NumberModel | None = None


def _init_worker() -> None:
    global _MODEL
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    _MODEL = NumberModel()


def _process_one(job: tuple[str, str]) -> tuple[np.ndarray, str] | None:
    path_str, label = job
    try:
        img = decode_photo(Path(path_str).read_bytes())
        found = card_or_area(img)
        if found[0] is None:
            return None
        card = found[0]
        reg_up = region_of_card(card)
        reg_dn = region_of_card(card.rotate(180))
        lps = _MODEL._run(np.stack([_warp_band(reg_up), _warp_band(reg_dn)], axis=0))
        s_up = ctc_log_prob(lps[0], label) / len(label)
        s_dn = ctc_log_prob(lps[1], label) / len(label)
        if s_dn > s_up:
            reg, lp, score = reg_dn, lps[1], s_dn
        else:
            reg, lp, score = reg_up, lps[0], s_up
        # Drop Pendulum / blank / wrong-printing listings, while keeping hard glare/sleeved examples.
        if score < -3.5:
            return None
        # If the current model is very confident it sees a DIFFERENT number, the listing's set code is likely wrong.
        top_text, top_lp = beam_search(lp, width=4)[0]
        if top_text and top_text != label and (top_lp / max(1, len(top_text))) >= -0.15 and score < -0.5:
            return None
        return reg, label
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train_dir", type=Path, help="e.g. ~/iris-train")
    ap.add_argument("out_dir", type=Path, help="e.g. ~/iris-train/numread")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    train_dir = args.train_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    meta = json.loads((train_dir / "rarity_ft/ebay_v2.json").read_text())
    db = sqlite3.connect(f"file:{train_dir / 'iris.db'}?mode=ro", uri=True)
    num_region = dict(db.execute(
        "SELECT DISTINCT c.number, l.region FROM cards c JOIN lists l ON l.id = c.list_id WHERE l.set_code != 'CUSTOM'"
    ).fetchall())
    ebay_dir = train_dir / "ebay"

    jobs: list[tuple[str, str]] = []
    for m in meta:
        num = m.get("number")
        photo = m.get("photo")
        if not num or not photo:
            continue
        p = ebay_dir / photo
        if not p.exists():
            continue
        reg = num_region.get(num, "")
        label = printed(num, reg) if reg else num.upper()
        if label and all(c in ALPHABET for c in label):
            jobs.append((str(p), label))
    if args.limit:
        jobs = jobs[:args.limit]

    print(f"Processing {len(jobs)} art-verified eBay photos with {args.workers} workers...", flush=True)
    t0 = time.time()
    regions: list[np.ndarray] = []
    labels: list[str] = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_one, jobs, chunksize=16), 1):
            if res is not None:
                regions.append(res[0])
                labels.append(res[1])
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done, kept {len(regions)} ({time.time() - t0:.1f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "ebay_regions.npy", np.stack(regions))
    (out_dir / "ebay_labels.json").write_text(json.dumps(labels))
    print(f"Saved {len(regions)} eBay regions -> {out_dir / 'ebay_regions.npy'}", flush=True)


if __name__ == "__main__":
    main()
