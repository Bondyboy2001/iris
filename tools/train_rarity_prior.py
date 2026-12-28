"""Builds a scan-pretrained Bayesian rarity prior (models/rarity-prior.json) from Yugipedia's official scans
using the exact feature pipeline a read uses: app/rarityread.py's RarityModel.features() on the shipped rarity.onnx
(fine-tuned and quantized, so a stock timm backbone's features wouldn't fit it). Scans are fetched once into
data/rarity-prior-scans/; their features are cached in data/rarity-prior-scans.npz and redone when the backbone changes.

Zero binder photos are touched, so evaluating app/raritylearn.py's held_out() with this prior is 100% leak-free.
Gives the rarity model knowledge of rare/unseen rarities (GUR, GScR, HGR, NPR, MLR, QCScR, CR, StR, etc.) even when
the binder has 0–2 copies of them, while letting binder photos adapt the weights to the user's camera and lighting.

    python tools/train_rarity_prior.py ~/iris-train --per-rarity 180 --out models/rarity-prior.json

data/card_images.tsv (title, filename, url) is read when data/iris.db has no card_images table.
"""

import argparse
import collections
import io
import json
import multiprocessing
import os
import random
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cardcrop import CROP_MARGIN
from app.raritylearn import BACKBONE_KEY, FOIL_BOOST, fit, head
from app.rarityread import FFT_FOIL_DIM, FOIL_DIM, MODEL_DIR, RarityModel, backbone_id, fft_foil_features

RARITIES = {
    "C", "R", "SR", "UR", "ScR", "UtR", "PScR", "QCScR", "GR", "StR", "PGR",
    "GUR", "GScR", "PlScR", "CR", "EScR", "HGR", "NPR", "MLR", "UPR", "SPR",
    "UScR", "20ScR", "MSR", "SFR", "ShR", "KCR", "ScPR",
}


def parse_rarity(filename: str) -> str | None:
    stem = filename.rsplit(".", 1)[0]
    if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        return None
    parts = stem.split("-")
    if len(parts) < 4:
        return None
    return next((p for p in parts[3:5] if p in RARITIES), None)


def fetch_one(client: httpx.Client, folder: Path, job: tuple[str, str, str]) -> tuple[str, Image.Image] | None:
    """The scan as a straightened card looks to a read (cardcrop's margin around it), fetched once into folder."""
    fname, url, rar = job
    path = folder / fname
    if not path.exists():
        urls = [url]
        if "img.yugipedia.com/" in url:
            pre, tail = url.split("img.yugipedia.com/", 1)
            urls.insert(0, f"{pre}img.yugipedia.com/thumb/{tail}/300px-{fname}")
        for u in urls:
            try:
                r = client.get(u, timeout=20.0)
                if r.status_code == 404 and "/thumb/" in u:
                    continue
                r.raise_for_status()
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                im.thumbnail((300, 440))
                im.save(path.with_suffix(".part.png"))
                path.with_suffix(".part.png").replace(path)
                break
            except Exception:
                continue
    try:
        im = Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return None
    return rar, ImageOps.expand(im, round(im.width * CROP_MARGIN), fill=(45, 45, 48))


_ebay_model = None


def _ebay_init() -> None:
    global _ebay_model
    from app.rarityread import RarityModel

    _ebay_model = RarityModel(MODEL_DIR)


def _ebay_one(path: str) -> tuple[str, np.ndarray, np.ndarray]:
    from app.cardcrop import best_view, card_or_area
    from app.photos import decode_photo

    try:
        card = best_view(card_or_area(decode_photo(Path(path).read_bytes())))
        # art_features() goes through the index's own embedder (art.onnx when shipped), so the artwork check
        # keeps working whatever backbone rarity.onnx is.
        feat = np.concatenate([_ebay_model.features(card), fft_foil_features(card)], axis=0)
        return Path(path).name, feat, _ebay_model.art_features(card)
    except (OSError, ValueError):
        return Path(path).name, np.zeros(0, np.float32), np.zeros(0, np.float32)


def ebay_features(data: Path) -> tuple[np.ndarray, list[str]]:
    """Features of the eBay photos (tools/ebay_photos.py) as a read makes them, found in the photo and straightened,
    kept in data/ebay/features.npz. A photo whose artwork isn't its card's is left out: a wrong listing, a back, a page
    of several cards. Artwork embeddings (name + ".art") are cached beside the rarity features and rebuilt whenever
    the art embedder changes."""
    from app.artmatch import ArtIndex
    from app.artread import embedder_id
    from app.raritylearn import BACKBONE_KEY

    EMBEDDER_KEY, ART_SUFFIX = "__embedder__", ".art"
    folder = data / "ebay"
    labels = json.loads((folder / "labels.json").read_text())
    path = folder / "features.npz"
    backbone, embedder = backbone_id(MODEL_DIR), embedder_id(MODEL_DIR)
    known: dict[str, np.ndarray] = {}
    art_known: dict[str, np.ndarray] = {}
    try:
        with np.load(path) as z:
            same_bb = str(z[BACKBONE_KEY]) == backbone
            same_art = EMBEDDER_KEY in z.files and str(z[EMBEDDER_KEY]) == embedder
            for k in z.files:
                if k in (BACKBONE_KEY, EMBEDDER_KEY):
                    continue
                if k.endswith(ART_SUFFIX):
                    if same_art:
                        art_known[k[: -len(ART_SUFFIX)]] = z[k]
                elif same_bb:
                    known[k] = z[k]
    except (OSError, ValueError, KeyError):
        pass
    todo = [name for name in sorted(labels) if name not in known or name not in art_known]
    if todo:
        t0 = time.time()
        # Each process runs its own copy of the backbone on a few threads: far quicker than one copy on all of them.
        workers = min(max(1, os.cpu_count() // 2), -(-len(todo) // 8))
        with multiprocessing.get_context("spawn").Pool(workers, _ebay_init) as pool:
            for i, (name, feats, art) in enumerate(
                    pool.imap_unordered(_ebay_one, [str(folder / n) for n in todo], 8)):
                known[name], art_known[name] = feats, art
                if i % 1000 == 999:
                    print(f"  eBay features {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        part = path.with_suffix(".part.npz")
        np.savez(part, **known, **{n + ART_SUFFIX: v for n, v in art_known.items()},
                 **{BACKBONE_KEY: np.array(backbone), EMBEDDER_KEY: np.array(embedder)})
        part.replace(path)
    named = [(name, label) for name, label in sorted(labels.items())
             if len(known.get(name, ())) and len(art_known.get(name, ()))]
    X = np.stack([known[name] for name, _ in named]).astype(np.float32)
    agree = ArtIndex(MODEL_DIR).agree_many(np.stack([art_known[name] for name, _ in named]),
                                          [label["title"] for _, label in named])
    return X[agree], [label["rarity"] for (_, label), ok in zip(named, agree) if ok]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--per-rarity", type=int, default=160)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=MODEL_DIR / "rarity-prior.json")
    ap.add_argument("--cache-npz", type=Path, default=None, help="optional path to cache extracted scan features")
    ap.add_argument("--ebay", action="store_true", help="add the photos tools/ebay_photos.py saved in data/ebay")
    args = ap.parse_args()

    data = args.data.expanduser()
    cache_path = args.cache_npz or (data / "rarity-prior-scans.npz")

    backbone = backbone_id(MODEL_DIR)
    expected_dim = None
    X = None
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if BACKBONE_KEY in z.files and str(z[BACKBONE_KEY]) == backbone and "fft" in z.files and bool(z["fft"]):
            X, y = z["X"].astype(np.float32), [str(r) for r in z["y"].tolist()]
            print(f"Loaded {len(y)} cached scan features from {cache_path}", flush=True)
    if X is None:
        rows: list[tuple[str, str]] = []
        try:
            db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
            rows = list(db.execute("SELECT filename, url FROM card_images"))
        except sqlite3.Error:
            pass
        if not rows:
            with open(data / "card_images.tsv") as f:
                rows = [(p[1], p[2].strip()) for p in (line.split("\t") for line in f) if len(p) >= 3]
        by_rar: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
        for fname, url in dict(rows).items():
            if (rar := parse_rarity(fname)) is not None:
                by_rar[rar].append((fname, url, rar))

        rng = random.Random(0)
        jobs: list[tuple[str, str, str]] = []
        for rar, pool in sorted(by_rar.items()):
            rng.shuffle(pool)
            jobs.extend(pool[:args.per_rarity])
        rng.shuffle(jobs)
        print(f"Fetching {len(jobs)} stratified scans across {len(by_rar)} rarities...", flush=True)

        folder = data / "rarity-prior-scans"
        folder.mkdir(parents=True, exist_ok=True)
        model = RarityModel(MODEL_DIR)
        xs: list[np.ndarray] = []
        ys: list[str] = []
        t0 = time.time()
        limits = httpx.Limits(max_connections=args.workers, max_keepalive_connections=args.workers)
        headers = {"User-Agent": "Iris card binder (personal collection app)"}
        with httpx.Client(headers=headers, limits=limits, follow_redirects=True) as client, ThreadPoolExecutor(args.workers) as pool:
            for res in pool.map(lambda j: fetch_one(client, folder, j), jobs):
                if res is None:
                    continue
                rar, card = res
                feat = np.concatenate([model.features(card), fft_foil_features(card)], axis=0)
                xs.append(feat.astype(np.float16))
                ys.append(rar)
                if len(ys) % 500 == 0:
                    print(f"  embedded {len(ys)}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)
        X_f16 = np.stack(xs, axis=0)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X_f16, y=np.array(ys), fft=np.array(True), **{BACKBONE_KEY: np.array(backbone)})
        X, y = X_f16.astype(np.float32), ys
        print(f"Cached {len(y)} scan features across {len(set(y))} rarities in {time.time() - t0:.1f}s", flush=True)

    if args.ebay:
        Xe, ye = ebay_features(data)
        print(f"Adding {len(ye)} eBay photos whose artwork is their card's", flush=True)
        X, y = np.concatenate([X, Xe]), y + ye

    counts = collections.Counter(y)
    # Keep rarities with at least 8 scans so each prior class is well-estimated
    keep = [i for i, r in enumerate(y) if counts[r] >= 8]
    X_k, y_k = X[keep], [y[i] for i in keep]
    fscale = np.ones(X_k.shape[1], dtype=np.float32)
    fscale[-(FOIL_DIM + FFT_FOIL_DIM) :] = FOIL_BOOST
    classes, W, b = fit(X_k, y_k, weight=1.0 / 0.05, feature_scale=fscale)
    prior_doc = head(classes, W, b, backbone=backbone, scans=len(y_k))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prior_doc))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} KB): {len(classes)} rarities ({', '.join(classes)})")


if __name__ == "__main__":
    main()
