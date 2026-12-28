"""Builds the compact artwork embedding index (models/artindex.npz) on the dedicated artwork embedder
(DINOv2-Small by default), exported as models/art.onnx so production matches artwork in a stronger
self-supervised space while rarity.onnx specialises in foil/rarity texture.

Combines:
- Pre-computed scan features in ~/iris-train/parts/*.npz (14k+ scans)
- Local cached 700px scans in ~/iris-train/numread/scans/*.webp (embedded fast on MPS/CUDA/CPU)
- Optional extra scan directories (e.g. data/large700/)

Deduplicates multiple printings that share identical artwork per card title (cosine sim >= 0.92 -> averaged into one
prototype) while preserving distinct alternate artworks for the same card (e.g. Dark Magician, Blue-Eyes).
The index records which embedder built it ("embedder"), so ArtIndex never silently matches another space's vectors.

    uv run --with torch --with timm python tools/build_artindex.py ~/iris-train
"""

import argparse
import hashlib
import io
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import timm
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.artmatch import INDEX_FILE, MODEL_DIR
from app.cardcrop import CROP_MARGIN
from app.rarityread import SIDE, crops

sys.path.insert(0, str(Path(__file__).resolve().parent / "numread"))
from data import scan_titles

# DINOv3-Small (patch-16, distilled from DINOv3 ViT-7B): 196 tokens vs DINOv2's 256 (~25-30% faster on CPU)
# and substantially sharper fine-grained retrieval under glare/sleeves. DINOv2-Small remains selectable via --arch.
ARCH = "vit_small_patch16_dinov3.lvd1689m"
ART_ONNX = "art.onnx"
DEDUP_SIM = 0.78
YGOPRODECK_API = "https://db.ygoprodeck.com/api/v7/cardinfo.php"


class _CleanForward(torch.nn.Module):
    """Wraps timm EVA/DINOv3 models with a single-arg forward(x) so TorchScript ONNX export doesn't trace default kwargs."""

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_head(self.backbone.forward_features(x))


class GeMArtEmbedder(torch.nn.Module):
    """Wraps a timm ViT/DINO/ConvNeXt backbone with signed-preserving patch/spatial pooling.

    For ViTs (DINOv2/DINOv3), combines L2-normed CLS token with L2-normed mean spatial patch tokens (preserving
    negative LayerNorm activations); for CNNs (ConvNeXt), blends GeM and avg pooling.
    """

    def __init__(self, backbone: torch.nn.Module, p: float = 3.0):
        super().__init__()
        self.backbone = backbone
        self.p = float(p)
        self._is_vit = hasattr(backbone, "forward_features") and hasattr(backbone, "num_prefix_tokens")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_vit:
            tokens = self.backbone.forward_features(x)  # (B, prefix + N_patch, D)
            n_pre = int(getattr(self.backbone, "num_prefix_tokens", 1))
            cls_tok = tokens[:, 0]
            patches = tokens[:, n_pre:]
            avg = patches.mean(dim=1)
            cls_n = cls_tok / (cls_tok.norm(dim=-1, keepdim=True) + 1e-8)
            pat_n = avg / (avg.norm(dim=-1, keepdim=True) + 1e-8)
            return 0.5 * (cls_n + pat_n)
        feat = self.backbone.forward_features(x)
        if feat.ndim == 4:
            gem = feat.clamp_min(1e-6).pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)
            avg = feat.mean(dim=(2, 3))
            return 0.5 * (gem + avg)
        return self.backbone.forward_head(feat)


def fit_whitening(vecs: np.ndarray, out_dim: int | None = None, eps: float = 1e-3, power: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Fits mean-centering + regularised PCA whitening (with power-law eigenvalue shrinkage) on L2-normed vectors."""
    X = _norm(vecs.astype(np.float32))
    mean = X.mean(axis=0).astype(np.float32)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(1, len(Xc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(-eigvals)
    k = len(order) if out_dim is None else min(int(out_dim), len(order))
    vals = np.maximum(eigvals[order[:k]], 0.0)
    vecs_k = eigvecs[:, order[:k]]
    mat = (vecs_k / np.power(vals + eps, power)[None, :]).astype(np.float32)
    return mean, mat


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def _embed_scans(scan_dirs: list[Path], db_path: Path, dev: torch.device, model: torch.nn.Module,
                 batch_size: int = 128) -> dict[str, list[np.ndarray]]:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    titles = scan_titles(db)

    jobs: list[tuple[Path, str]] = []
    seen_stems: set[str] = set()
    for sdir in scan_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.glob("*.webp")):
            if p.stem in seen_stems:
                continue
            title = titles.get(p.stem)
            if title:
                seen_stems.add(p.stem)
                jobs.append((p, title))
    if not jobs:
        return {}

    print(f"Embedding {len(jobs)} local scans on {dev}...", flush=True)
    by_title: dict[str, list[np.ndarray]] = defaultdict(list)
    buf_imgs: list[np.ndarray] = []
    buf_titles: list[str] = []

    def flush():
        if not buf_imgs:
            return
        x = torch.from_numpy(np.stack(buf_imgs, axis=0)).to(dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(x)
        feats = out.float().cpu().numpy()
        for t, vec in zip(buf_titles, feats):
            by_title[t].append(vec)
        buf_imgs.clear()
        buf_titles.clear()

    t0 = time.time()
    for i, (path, title) in enumerate(jobs, 1):
        try:
            card = Image.open(path).convert("RGB")
            card = ImageOps.expand(card, round(card.width * CROP_MARGIN), fill=(45, 45, 48))
            # crops(card)[1] is the exact artwork crop matching RarityModel.features()[1280:2560]
            buf_imgs.append(crops(card)[1])
            buf_titles.append(title)
        except Exception:
            continue
        if len(buf_imgs) >= batch_size:
            flush()
        if i % 2000 == 0:
            print(f"  embedded {i}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)
    flush()
    print(f"Embedded {len(jobs)} scans across {len(by_title)} cards in {time.time() - t0:.1f}s", flush=True)
    return by_title


def _embed_photos(data: Path, dev: torch.device, model: torch.nn.Module,
                  batch_size: int = 64) -> dict[str, list[np.ndarray]]:
    """Embeds the binder's own front photos, found and straightened as a read does, under their card's title: real
    photos (sleeves, glare, phone colour) are what a read is matched against, and they cover cards with no scan."""
    from app.cardcrop import best_view, card_or_area
    from app.photos import decode_photo

    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    jobs = []
    for photo, title in db.execute(
            "SELECT p.front_photo, c.card_title FROM copies p JOIN lists l ON l.id = p.list_id "
            "JOIN cards c ON c.list_id = p.list_id AND c.number = p.number "
            "WHERE p.front_photo IS NOT NULL AND l.set_code != 'CUSTOM'"):
        path = next((q for q in (data / "photos" / "originals" / photo, data / "photos" / photo) if q.exists()), None)
        if path:
            jobs.append((path, title))
    print(f"Embedding {len(jobs)} binder photos on {dev}...", flush=True)
    by_title: dict[str, list[np.ndarray]] = defaultdict(list)
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        imgs = [crops(best_view(card_or_area(decode_photo(p.read_bytes()))))[1] for p, _ in chunk]
        with torch.no_grad():
            feats = model(torch.from_numpy(np.stack(imgs)).to(dev)).float().cpu().numpy()
        for (_, title), vec in zip(chunk, feats):
            by_title[title].append(vec)
    return by_title


def cluster_card_vectors(vecs: list[np.ndarray], sim_thresh: float = DEDUP_SIM) -> list[np.ndarray]:
    """Merges near-identical reprints of the same artwork while keeping distinct alt arts separate."""
    clusters: list[list[np.ndarray]] = []
    centroids: list[np.ndarray] = []
    for raw in vecs:
        v = _norm(raw.astype(np.float32))
        best_i, best_s = -1, -1.0
        for i, c in enumerate(centroids):
            s = float(np.dot(v, c))
            if s > best_s:
                best_i, best_s = i, s
        if best_s >= sim_thresh:
            clusters[best_i].append(v)
            centroids[best_i] = _norm(np.mean(clusters[best_i], axis=0))
        else:
            clusters.append([v])
            centroids.append(v)
    return centroids


def _embed_ygoprodeck(existing_titles: set[str], db_path: Path, dev: torch.device, model: torch.nn.Module,
                      workers: int = 16, batch_size: int = 128) -> dict[str, list[np.ndarray]]:
    """Fetches missing unique Yu-Gi-Oh! card artworks from YGOProDeck and embeds their artwork crop."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db_titles = {t for (t,) in db.execute("SELECT DISTINCT card_title FROM cards WHERE card_title IS NOT NULL")}
    lower_map = {t.lower(): t for t in db_titles}

    print("Fetching card list from YGOProDeck API...", flush=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(YGOPRODECK_API)
        resp.raise_for_status()
        cards_json = resp.json().get("data", [])

    jobs: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for card in cards_json:
        raw_name = str(card.get("name", "")).strip()
        title = raw_name if raw_name in db_titles else lower_map.get(raw_name.lower(), raw_name)
        if not title or title in existing_titles:
            continue
        # Take up to 2 artworks per card (primary + first alt art) to keep index compact
        for img_obj in card.get("card_images", [])[:2]:
            url = img_obj.get("image_url_small") or img_obj.get("image_url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                jobs.append((title, url))

    if not jobs:
        print("No missing YGOProDeck artworks to fetch.", flush=True)
        return {}
    print(f"Fetching & embedding {len(jobs)} missing artworks ({len({t for t, _ in jobs})} cards) on {dev}...", flush=True)

    by_title: dict[str, list[np.ndarray]] = defaultdict(list)
    buf_imgs: list[np.ndarray] = []
    buf_titles: list[str] = []

    def fetch(job: tuple[str, str]) -> tuple[str, np.ndarray] | None:
        title, url = job
        try:
            r = client.get(url, timeout=20.0)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            card = ImageOps.expand(im, round(im.width * CROP_MARGIN), fill=(45, 45, 48))
            return title, crops(card)[1]
        except Exception:
            return None

    def flush():
        if not buf_imgs:
            return
        x = torch.from_numpy(np.stack(buf_imgs, axis=0)).to(dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(x)
        feats = out.float().cpu().numpy()
        for t, vec in zip(buf_titles, feats):
            by_title[t].append(vec)
        buf_imgs.clear()
        buf_titles.clear()

    t0 = time.time()
    done = 0
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    with httpx.Client(headers={"User-Agent": "Iris card binder (personal collection app)"},
                      limits=limits, follow_redirects=True) as client:
        with ThreadPoolExecutor(workers) as pool:
            for res in pool.map(fetch, jobs):
                if res is None:
                    continue
                buf_titles.append(res[0])
                buf_imgs.append(res[1])
                done += 1
                if len(buf_imgs) >= batch_size:
                    flush()
                if done % 2000 == 0:
                    print(f"  embedded {done}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)
    flush()
    print(f"Embedded {done} YGOProDeck artworks across {len(by_title)} new cards in {time.time() - t0:.1f}s", flush=True)
    return by_title


def export_art(model: torch.nn.Module, out: Path) -> str:
    """Exports the artwork embedder as art.onnx (the runtime twin of the index build) and returns its embedder tag:
    "art:" + the same hash app.artread.embedder_id() works out for the file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.cpu().eval(), torch.zeros(1, 3, SIDE, SIDE), str(out), input_names=["crops"],
                      output_names=["features"], dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}},
                      opset_version=17, dynamo=False)
    return "art:" + hashlib.sha256(out.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="Training data dir (~/iris-train)")
    ap.add_argument("--arch", default=ARCH, help="timm arch for the artwork embedder and exported art.onnx")
    ap.add_argument("--out", type=Path, default=MODEL_DIR / INDEX_FILE)
    ap.add_argument("--art-out", type=Path, default=MODEL_DIR / ART_ONNX,
                    help="where the artwork embedder ONNX is written (the embedder tag is hashed from it)")
    ap.add_argument("--no-export-art", action="store_true",
                    help="skip writing art.onnx (only for rebuilding an index on the rarity backbone itself)")
    ap.add_argument("--extra-scans", type=Path, nargs="*", default=[Path("data/large700")])
    ap.add_argument("--ygoprodeck", action="store_true", help="also embed all missing Yu-Gi-Oh! cards via YGOProDeck")
    ap.add_argument("--base-index", type=Path, default=None,
                    help="existing artindex.npz to extend: only --extra-scans and --photos are embedded on top of it")
    ap.add_argument("--photos", action="store_true", help="also embed the binder's own front photos")
    ap.add_argument("--gem", action="store_true", help="wrap backbone with GeM spatial pooling (CLS + GeM patches)")
    ap.add_argument("--gem-p", type=float, default=3.0, help="GeM pooling exponent")
    ap.add_argument("--whiten", action="store_true", help="fit PCA whitening on scan prototypes and save in artindex.npz")
    ap.add_argument("--whiten-dim", type=int, default=0, help="whitened output dimension (0 = keep full dim)")
    args = ap.parse_args()

    data = args.data.expanduser()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    try:
        base_model = timm.create_model(args.arch, pretrained=True, num_classes=0, img_size=SIDE)
    except TypeError:
        base_model = timm.create_model(args.arch, pretrained=True, num_classes=0)
    model: torch.nn.Module = GeMArtEmbedder(base_model, p=args.gem_p) if args.gem else _CleanForward(base_model)
    model = model.eval().to(dev)

    # The index's embedder tag: hashed from the exported ONNX so app.artread.embedder_id() recognises it.
    # Without an export, the runtime can't reproduce these vectors at all — tag the torch arch so ArtIndex
    # refuses to match rather than silently comparing the wrong space.
    if args.no_export_art:
        embedder = f"torch:{args.arch}"
    else:
        embedder = export_art(model, args.art_out)
        model.to(dev)  # export leaves the model on CPU
    print(f"Artwork embedder: {args.arch} -> {args.art_out if not args.no_export_art else '(unchanged)'} ({embedder})",
          flush=True)

    by_title: dict[str, list[np.ndarray]] = defaultdict(list)
    if args.base_index and args.base_index.expanduser().exists():
        z = np.load(args.base_index.expanduser(), allow_pickle=False)
        base_embedder = str(z["embedder"]) if "embedder" in z.files else None
        if base_embedder != embedder:
            raise SystemExit(
                f"--base-index was built by {base_embedder or 'the rarity backbone (untagged)'}, not {embedder}: "
                "embedding spaces can't be mixed. Rebuild without --base-index.")
        for t, v in zip(z["titles"].tolist(), z["vectors"].astype(np.float32)):
            by_title[str(t)].append(v)
        print(f"Loaded {len(by_title)} base cards from {args.base_index}", flush=True)
        scan_dirs = [p.expanduser() for p in args.extra_scans]
    else:
        scan_dirs = [data / "numread" / "scans", *[p.expanduser() for p in args.extra_scans]]
    for t, vs in _embed_scans(scan_dirs, data / "iris.db", dev, model).items():
        by_title[t].extend(vs)
    if args.photos:
        for t, vs in _embed_photos(data, dev, model).items():
            by_title[t].extend(vs)

    if args.ygoprodeck:
        ygo = _embed_ygoprodeck(set(by_title), data / "iris.db", dev, model)
        for t, vs in ygo.items():
            by_title[t].extend(vs)

    titles_out: list[str] = []
    vecs_out: list[np.ndarray] = []
    for title in sorted(by_title):
        for proto in cluster_card_vectors(by_title[title]):
            titles_out.append(title)
            vecs_out.append(proto.astype(np.float32))

    mat = np.stack(vecs_out, axis=0)
    extra_npz: dict[str, np.ndarray] = {}
    if args.whiten:
        w_dim = args.whiten_dim if args.whiten_dim > 0 else mat.shape[1]
        w_mean, w_mat = fit_whitening(mat, out_dim=w_dim)
        mat = _norm((_norm(mat) - w_mean) @ w_mat)
        extra_npz["whiten_mean"] = w_mean.astype(np.float32)
        extra_npz["whiten_mat"] = w_mat.astype(np.float32)
        print(f"Fitted PCA whitening: {w_mean.shape[0]} -> {mat.shape[1]} dims", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, vectors=mat.astype(np.float16), titles=np.array(titles_out),
                        embedder=np.array(embedder), **extra_npz)
    print(f"Wrote {args.out}: {len(by_title)} unique cards, {len(titles_out)} artwork prototypes, "
          f"{args.out.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
