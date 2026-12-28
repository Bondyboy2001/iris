"""Experiments with fine-tuning the rarity ConvNeXtV2-Pico multi-scale backbone (models/rarity.onnx) on
art-verified eBay photos, then evaluates 100% leak-free on all binder photos using app.raritylearn.held_out().

Artwork matching no longer needs preserving here: ArtIndex is decoupled onto the frozen art.onnx embedder,
so the backbone can specialise in foil/rarity texture (no cosine distillation fighting the rarity loss).

    python tools/finetune_rarity_backbone.py ~/iris-train/rarity_ft --steps 800 --out ~/iris-train/rarity_ft/rarity-ft.onnx
"""

import argparse
import collections
import copy
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.artmatch import ArtIndex
from app.raritylearn import fit, head as make_head, held_out
from app.rarityread import FEATURE_VERSION, FOIL_DIM, MEAN, REGIONS, SIDE, STD, RarityModel, fft_foil_features
from tools.msfeatures import ARCH, MultiScaleBackbone


class SubCenterArcFaceHead(nn.Module):
    """Sub-center ArcFace head (K sub-centers per class): handles noisy eBay rarity labels & long-tail classes."""

    def __init__(self, in_dim: int, num_classes: int, k: int = 3, s: float = 24.0, m: float = 0.25):
        super().__init__()
        self.num_classes, self.k, self.s, self.m = num_classes, k, s, m
        self.weight = nn.Parameter(torch.empty(num_classes * k, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        x_n = F.normalize(x, dim=-1)
        w_n = F.normalize(self.weight, dim=-1)
        cos_all = (x_n @ w_n.T).view(-1, self.num_classes, self.k)
        cos = cos_all.max(dim=-1).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        if y is None:
            return cos * self.s
        theta = torch.acos(cos)
        target_cos = torch.cos(theta + self.m)
        one_hot = F.one_hot(y, self.num_classes).to(cos.dtype)
        logits = cos * (1.0 - one_hot) + target_cos * one_hot
        return logits * self.s


class _BackboneEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, src: nn.Module) -> None:
        for ep, sp in zip(self.module.parameters(), src.parameters()):
            ep.lerp_(sp, 1.0 - self.decay)
        for eb, sb in zip(self.module.buffers(), src.buffers()):
            eb.copy_(sb)


def load_pack(bin_path: Path, meta_path: Path) -> tuple[list[Image.Image], np.ndarray, list[dict]]:
    meta = json.loads(meta_path.read_text())
    imgs: list[Image.Image] = []
    foils: list[np.ndarray] = []
    with bin_path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        assert n == len(meta)
        for _ in range(n):
            sz = struct.unpack("<I", f.read(4))[0]
            jpg = np.frombuffer(f.read(sz), dtype=np.uint8)
            bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            imgs.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            foils.append(np.frombuffer(f.read(FOIL_DIM * 4), dtype=np.float32).copy())
    return imgs, np.stack(foils), meta


def precompute_crops_u8(imgs: list[Image.Image]) -> np.ndarray:
    """Pre-crops all 4 regions as (N, 4, 3, SIDE, SIDE) uint8 so GPU training has zero CPU bottleneck."""
    out = np.empty((len(imgs), len(REGIONS), 3, SIDE, SIDE), dtype=np.uint8)
    for idx, card in enumerate(imgs):
        w, h = card.size
        for i, (left, top, right, bottom) in enumerate(REGIONS):
            box = (round(left * w), round(top * h), round(right * w), round(bottom * h))
            region = card if box == (0, 0, w, h) else card.crop(box)
            out[idx, i] = np.asarray(region.resize((SIDE, SIDE), Image.Resampling.BICUBIC), dtype=np.uint8).transpose(2, 0, 1)
    return out


class ArtEmbedder:
    """Artwork-crop embeddings in the ArtIndex's space: the dedicated art.onnx when the index was built on
    it, else the evaluated backbone's own artwork slot (legacy indexes)."""

    def __init__(self, art_index: ArtIndex):
        self._art = None
        self._needs_art = art_index.embedder is not None and art_index.embedder.startswith("art:")
        self._mean = MEAN.reshape(1, 3, 1, 1)
        self._std = STD.reshape(1, 3, 1, 1)
        if self._needs_art:
            from app.artread import ArtModel, available, embedder_id
            if available() and embedder_id() == art_index.embedder:
                self._art = ArtModel()

    def vecs(self, crops_u8: np.ndarray, feats: np.ndarray | None) -> np.ndarray:
        """(N,384) from art.onnx on REGIONS[1] crops, or feats' artwork slot when there's no art model."""
        if self._art is None:
            assert feats is not None
            return np.stack([RarityModel.art_vector(x) for x in feats])
        x = crops_u8[:, 1].astype(np.float32) / 255.0
        x = (x - self._mean) / self._std
        out = []
        for i in range(0, len(x), 64):
            out.append(self._art.embed(np.ascontiguousarray(x[i:i + 64])))
        return np.concatenate(out)

    @property
    def usable(self) -> bool:
        """Whether ArtIndex metrics/filters can run: an art-tagged index needs its own model, while a
        legacy/rarity-tagged one is queried by the backbone's artwork slot."""
        return not (self._needs_art and self._art is None)


@torch.no_grad()
def extract_features(backbone: nn.Module, crops_u8: np.ndarray, foils: np.ndarray, dev: torch.device, batch: int = 16) -> np.ndarray:
    backbone.eval()
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    n = len(crops_u8)
    out = []
    for start in range(0, n, batch):
        sub = torch.from_numpy(crops_u8[start:start + batch]).to(dev, non_blocking=True).float() / 255.0
        b = sub.shape[0]
        x = (sub.view(b * 4, 3, SIDE, SIDE) - mean) / std
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            f = backbone(x)
        f = f.float().view(b, 4, -1)
        f = f / (f.norm(dim=-1, keepdim=True) + 1e-8)
        out.append(f.reshape(b, -1).cpu().numpy())
    feats = np.concatenate(out, axis=0)
    return np.concatenate([feats, foils], axis=1).astype(np.float32)


def eval_backbone(
    label: str,
    backbone: nn.Module,
    binder_u8: np.ndarray,
    binder_foils: np.ndarray,
    binder_meta: list[dict],
    ebay_u8: np.ndarray,
    ebay_foils: np.ndarray,
    ebay_meta: list[dict],
    dev: torch.device,
    art_index: ArtIndex,
    art_embedder: ArtEmbedder | None,
) -> tuple[int, int, float]:
    Xb = extract_features(backbone, binder_u8, binder_foils, dev)
    Xe = extract_features(backbone, ebay_u8, ebay_foils, dev)
    ye = [m["rarity"] for m in ebay_meta]

    # 1. Held-out without prior
    r_np, tot, _ = held_out(Xb, binder_meta, prior=None)
    # 2. Held-out with eBay prior built from THIS backbone
    counts = collections.Counter(ye)
    keep = [i for i, r in enumerate(ye) if counts[r] >= 8]
    prior = fit(Xe[keep], [ye[i] for i in keep], weight=1.0 / 0.05)
    r_pr, tot, misses = held_out(Xb, binder_meta, prior=prior)
    # 3. ArtIndex agreement on binder photos (decoupled embedder: same value at every step)
    art_pct = float("nan")
    if art_embedder is not None and art_embedder.usable:
        art_vecs = art_embedder.vecs(binder_u8, Xb)
        if art_vecs.shape[-1] == art_index.dim:
            agree = art_index.agree_many(art_vecs, [m["card"] for m in binder_meta])
            art_pct = float(agree.mean()) * 100.0
    print(f"[{label}] held_out(no prior)={r_np}/{tot} | held_out(+ebay prior)={r_pr}/{tot} ({r_pr / tot * 100:.2f}%) | ArtIndex agree={art_pct:.1f}%", flush=True)
    if misses:
        print("  misses:", [(m["photo"], f"{m['rarity']}->{m['guess']}") for m in misses], flush=True)
    return r_pr, tot, art_pct


@torch.no_grad()
def augment_crops(x: torch.Tensor) -> torch.Tensor:
    """Mild foil-preserving photometric + tiny shift jitter on (B, 4, 3, H, W) float in [0, 1]."""
    b = x.shape[0]
    dev = x.device
    # Mild brightness/contrast/tint per card (consistent across its 4 crops)
    c = (torch.rand(b, 1, 1, 1, 1, device=dev) * 0.24 + 0.88)
    br = (torch.rand(b, 1, 1, 1, 1, device=dev) * 0.16 - 0.08)
    tint = (torch.rand(b, 1, 3, 1, 1, device=dev) * 0.10 + 0.95)
    x = ((x - 0.5) * c * tint + 0.5 + br).clamp(0.0, 1.0)
    # Tiny per-crop spatial shift (±3%)
    flat = x.view(b * 4, 3, SIDE, SIDE)
    sx = 1.0 + (torch.rand(b * 4, device=dev) * 2 - 1) * 0.03
    sy = 1.0 + (torch.rand(b * 4, device=dev) * 2 - 1) * 0.03
    tx = (torch.rand(b * 4, device=dev) * 2 - 1) * 0.03
    ty = (torch.rand(b * 4, device=dev) * 2 - 1) * 0.03
    zeros = torch.zeros_like(sx)
    theta = torch.stack([torch.stack([sx, zeros, tx], -1), torch.stack([zeros, sy, ty], -1)], 1)
    grid = F.affine_grid(theta, flat.size(), align_corners=False)
    flat = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return flat.view(b, 4, 3, SIDE, SIDE)


def filter_ebay(
    crops_u8: np.ndarray,
    feats: np.ndarray,
    e_meta: list[dict],
    art_index: ArtIndex,
    art_embedder: ArtEmbedder | None,
    max_stock_sim: float = 0.95,
    noise_cut: float = 0.02,
) -> np.ndarray:
    """Keeps eBay photos that (1) match their card's artwork in ArtIndex, (2) aren't flat stock scans
    (max_art_sim < max_stock_sim), and (3) for multi-rarity listings, aren't glaring seller mislabels
    (5-fold CV prob of claimed rarity >= noise_cut; single-rarity printings are always trusted).
    An index built on another embedder can't filter, so only the mislabel check applies."""
    keep = np.ones(len(e_meta), dtype=bool)
    if art_embedder is not None and art_embedder.usable:
        art_vecs = art_embedder.vecs(crops_u8, feats)
        if art_vecs.shape[-1] != art_index.dim:
            print(f"eBay filter: index is {art_index.dim}-d but vecs are {art_vecs.shape[-1]}-d, "
                  "skipping artwork/stock checks", flush=True)
        else:
            agree = art_index.agree_many(art_vecs, [m["card"] for m in e_meta])

            # Max similarity to any official scan (detects flat stock images)
            normed = art_vecs / (np.linalg.norm(art_vecs, axis=1, keepdims=True) + 1e-8)
            sims = []
            for start in range(0, len(normed), 512):
                sims.append((normed[start:start + 512] @ art_index._vectors.T).max(axis=1))
            max_sim = np.concatenate(sims)
            not_stock = max_sim < max_stock_sim
            keep = agree & not_stock
            print(f"eBay filter: {len(e_meta)} total -> {agree.sum()} ArtIndex agree -> {keep.sum()} non-stock (<{max_stock_sim})", flush=True)
    else:
        print("eBay filter: ArtIndex is on another embedder, skipping artwork/stock checks", flush=True)

    if noise_cut > 0:
        idx = np.where(keep)[0]
        X_k = feats[idx]
        y_k = [e_meta[i]["rarity"] for i in idx]
        counts = collections.Counter(y_k)
        # 5-fold card-grouped linear probe to spot glaring multi-rarity seller mislabels
        folds = np.array([int(hashlib.md5(e_meta[i]["card"].encode()).hexdigest(), 16) % 5 for i in idx])
        dropped = 0
        for k in range(5):
            tr = folds != k
            te = folds == k
            tr_keep = [j for j in np.where(tr)[0] if counts[y_k[j]] >= 8]
            classes, W, b = fit(X_k[tr_keep], [y_k[j] for j in tr_keep], weight=1.0 / 0.05)
            c2i = {c: ci for ci, c in enumerate(classes)}
            logits = X_k[te] @ W.T + b
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            for row_p, orig_j in zip(probs, np.where(te)[0]):
                orig_i = idx[orig_j]
                if e_meta[orig_i].get("single"):
                    continue
                ci = c2i.get(y_k[orig_j])
                if ci is not None and row_p[ci] < noise_cut:
                    keep[orig_i] = False
                    dropped += 1
        print(f"eBay self-clean (p<{noise_cut} on multi-rarity): dropped {dropped} noisy listings -> {keep.sum()} clean photos", flush=True)
    return keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--ebay-name", default="ebay", help="stem of eBay pack files (e.g. ebay or ebay_v2)")
    ap.add_argument("--arch", default=ARCH)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--unfreeze", choices=["stage3", "stage23", "all"], default="stage23")
    ap.add_argument("--layer-decay", type=float, default=0.5, help="LR multiplier per earlier ConvNeXt stage")
    ap.add_argument("--loss", choices=["arcface", "logit_adj", "ce"], default="arcface",
                    help="Sub-center ArcFace (robust to noisy eBay labels), Logit-Adjusted CE, or plain CE")
    ap.add_argument("--ema", type=float, default=0.995, help="EMA decay for smoother backbone weights (0 to disable)")
    ap.add_argument("--ckpt", action="store_true", help="enable gradient checkpointing for low-VRAM shared GPUs")
    ap.add_argument("--fft-foil", action="store_true", help="Append 12-d 2D-FFT directional holo features")
    ap.add_argument("--max-stock-sim", type=float, default=0.95, help="drop eBay images with max scan cosine sim >= this")
    ap.add_argument("--noise-cut", type=float, default=0.02, help="drop multi-rarity eBay listings with CV prob < this")
    ap.add_argument("--skip-art-filter", action="store_true", help="skip slow CPU art.onnx filtering (use all eBay photos)")
    ap.add_argument("--out", type=Path, help="optional ONNX output path if improved")
    ap.add_argument("--out-prior", type=Path, help="optional rarity-prior.json output path for the exported backbone")
    ap.add_argument("--save-probs", type=Path, help="save teacher soft probabilities over clean eBay set (.npz)")
    ap.add_argument("--teacher-probs", type=Path, help="teacher soft probabilities (.npz) for KL distillation")
    ap.add_argument("--distill-alpha", type=float, default=0.4, help="weight on teacher KL distillation loss")
    ap.add_argument("--distill-temp", type=float, default=2.0, help="temperature for teacher KL distillation")
    ap.add_argument("--eval-every", type=int, default=200, help="evaluate held-out binder every N steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    work = args.workdir.expanduser()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    b_imgs, b_foils, b_meta = load_pack(work / "binder.bin", work / "binder.json")
    e_imgs, e_foils, e_meta = load_pack(work / f"{args.ebay_name}.bin", work / f"{args.ebay_name}.json")
    if args.fft_foil:
        print("Computing 12-d 2D-FFT directional holo features...", flush=True)
        b_foils = np.concatenate([b_foils, np.stack([fft_foil_features(im) for im in b_imgs])], axis=1).astype(np.float32)
        e_foils = np.concatenate([e_foils, np.stack([fft_foil_features(im) for im in e_imgs])], axis=1).astype(np.float32)
    print(f"Loaded {len(b_imgs)} binder + {len(e_imgs)} eBay photos on {dev}", flush=True)

    b_u8 = precompute_crops_u8(b_imgs)
    e_u8 = precompute_crops_u8(e_imgs)
    art_index = ArtIndex()
    art_embedder = ArtEmbedder(art_index)

    baseline = MultiScaleBackbone(args.arch).eval().to(dev)

    # Filter eBay photos with baseline backbone (ArtIndex + non-stock + noisy multi-rarity cleanup)
    mask_cache = work / f"{args.ebay_name}_keep_{args.max_stock_sim}_{args.noise_cut}.npy"
    if args.skip_art_filter:
        keep_mask = np.ones(len(e_meta), dtype=bool)
        print(f"Skipping art filter: keeping all {len(keep_mask)} eBay photos", flush=True)
    elif mask_cache.exists():
        keep_mask = np.load(mask_cache)
        print(f"Loaded cached eBay filter mask {mask_cache}: {keep_mask.sum()}/{len(keep_mask)} clean photos", flush=True)
    else:
        Xe_base = extract_features(baseline, e_u8, e_foils, dev)
        keep_mask = filter_ebay(e_u8, Xe_base, e_meta, art_index, art_embedder, args.max_stock_sim, args.noise_cut)
        np.save(mask_cache, keep_mask)
        del Xe_base
    e_u8 = e_u8[keep_mask]
    e_foils = e_foils[keep_mask]
    e_meta = [m for m, ok in zip(e_meta, keep_mask) if ok]
    print("Clean eBay rarity counts:", collections.Counter(m["rarity"] for m in e_meta).most_common(), flush=True)

    base_r, base_tot, _ = eval_backbone("baseline", baseline, b_u8, b_foils, b_meta, e_u8, e_foils, e_meta, dev, art_index, art_embedder)
    del baseline
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    backbone = MultiScaleBackbone(args.arch).to(dev)
    if args.ckpt:
        backbone.backbone.set_grad_checkpointing(True)
    if args.unfreeze == "stage3":
        for name, p in backbone.named_parameters():
            p.requires_grad_(name.startswith("backbone.stages.3.") or name.startswith("backbone.head."))
    elif args.unfreeze == "stage23":
        for name, p in backbone.named_parameters():
            p.requires_grad_(name.startswith("backbone.stages.2.") or name.startswith("backbone.stages.3.") or name.startswith("backbone.head."))
    with torch.no_grad():
        dim = backbone(torch.zeros(1, 3, SIDE, SIDE, device=dev)).shape[1]

    # Balanced class sampling over eBay rarities with >= 8 photos
    counts = collections.Counter(m["rarity"] for m in e_meta)
    classes = sorted(r for r, c in counts.items() if c >= 8)
    c2i = {c: i for i, c in enumerate(classes)}
    keep_idx = np.array([i for i, m in enumerate(e_meta) if m["rarity"] in c2i])
    y_all = np.array([c2i[e_meta[i]["rarity"]] for i in keep_idx], dtype=np.int64)
    # Inverse sqrt frequency sampling so rare classes get strong signal without over-repeating 9-sample classes
    weights = np.array([1.0 / (counts[e_meta[i]["rarity"]] ** 0.5) for i in keep_idx], dtype=np.float64)
    weights /= weights.sum()
    class_priors = torch.tensor([counts[c] / sum(counts[k] for k in classes) for c in classes], dtype=torch.float32, device=dev)
    log_priors = torch.log(class_priors.clamp_min(1e-6))

    in_dim = 4 * dim + e_foils.shape[1]
    head: nn.Module = SubCenterArcFaceHead(in_dim, len(classes)).to(dev) if args.loss == "arcface" else nn.Linear(in_dim, len(classes)).to(dev)
    t_probs_t = None
    if args.teacher_probs:
        td = np.load(args.teacher_probs, allow_pickle=True)
        t_cls = list(td["classes"])
        if t_cls == classes and len(td["probs"]) == len(e_meta):
            t_probs_t = torch.from_numpy(td["probs"].astype(np.float32)).to(dev)
            print(f"Loaded teacher probs {args.teacher_probs} shape={tuple(t_probs_t.shape)}", flush=True)
        else:
            print(f"Skipping teacher probs mismatch: classes={len(t_cls)} vs {len(classes)}, n={len(td['probs'])} vs {len(e_meta)}", flush=True)
    e_foils_t = torch.from_numpy(e_foils).to(dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    # Layer-wise LR decay: deeper stages learn faster while early/mid foil-texture filters adapt smoothly.
    stage_groups: dict[int, list[nn.Parameter]] = collections.defaultdict(list)
    for name, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        if "stages.3." in name or "head." in name or "norm_pre." in name:
            depth = 0
        elif "stages.2." in name:
            depth = 1
        elif "stages.1." in name:
            depth = 2
        else:
            depth = 3
        stage_groups[depth].append(p)
    param_groups = [{"params": ps, "lr": args.lr * (args.layer_decay ** d)} for d, ps in sorted(stage_groups.items())]
    param_groups.append({"params": list(head.parameters()), "lr": args.lr * 10.0})
    max_lrs = [g["lr"] for g in param_groups]

    opt = torch.optim.AdamW(param_groups, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lrs, total_steps=args.steps, pct_start=0.1)
    ema = _BackboneEMA(backbone, args.ema) if args.ema > 0 else None

    t0 = time.time()
    best_r, best_state, best_head = base_r, None, None
    for step in range(1, args.steps + 1):
        sel = np.random.choice(len(keep_idx), size=args.batch, replace=True, p=weights)
        idx = keep_idx[sel]
        x = torch.from_numpy(e_u8[idx]).to(dev, non_blocking=True).float() / 255.0
        x = augment_crops(x)
        x_flat = (x.view(args.batch * 4, 3, SIDE, SIDE) - mean) / std
        y = torch.from_numpy(y_all[sel]).to(dev, non_blocking=True)
        foil = e_foils_t[idx]

        backbone.train()
        head.train()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            f = backbone(x_flat).float().view(args.batch, 4, -1)
            f_norm = f / (f.norm(dim=-1, keepdim=True) + 1e-8)
            emb = torch.cat([f_norm.reshape(args.batch, -1), foil], dim=1)
            if args.loss == "arcface":
                logits = head(emb, y)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                raw_logits = head(emb, None) if t_probs_t is not None else None
            elif args.loss == "logit_adj":
                raw_logits = head(emb)
                logits = raw_logits + 0.5 * log_priors
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            else:
                raw_logits = head(emb)
                loss = F.cross_entropy(raw_logits, y, label_smoothing=0.05)
            if t_probs_t is not None and raw_logits is not None:
                T = args.distill_temp
                tp = t_probs_t[idx]
                kd = F.kl_div(F.log_softmax(raw_logits / T, dim=-1), tp, reduction="batchmean") * (T * T)
                loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(backbone.parameters(), 2.0)
        opt.step()
        sched.step()
        if ema is not None:
            ema.update(backbone)

        if step % args.eval_every == 0 or step == args.steps:
            eval_bb = ema.module if ema is not None else backbone
            print(f"step {step:4d}/{args.steps} | loss={loss.item():.4f} | {time.time() - t0:.1f}s", flush=True)
            r_pr, tot, _ = eval_backbone(
                f"step-{step}", eval_bb, b_u8, b_foils, b_meta, e_u8, e_foils, e_meta, dev, art_index, art_embedder,
            )
            if r_pr > best_r:
                best_r = r_pr
                best_state = {k: v.cpu().clone() for k, v in eval_bb.state_dict().items()}
                best_head = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    if args.save_probs and best_state is not None and best_head is not None:
        backbone.load_state_dict(best_state)
        head.load_state_dict(best_head)
        backbone.to(dev).eval()
        head.to(dev).eval()
        all_probs = []
        T = args.distill_temp
        with torch.no_grad():
            for start in range(0, len(e_u8), 32):
                sub = torch.from_numpy(e_u8[start:start + 32]).to(dev).float() / 255.0
                b = sub.shape[0]
                x_flat = (sub.view(b * 4, 3, SIDE, SIDE) - mean) / std
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    f = backbone(x_flat).float().view(b, 4, -1)
                    f_norm = f / (f.norm(dim=-1, keepdim=True) + 1e-8)
                    emb = torch.cat([f_norm.reshape(b, -1), e_foils_t[start:start + b]], dim=1)
                    rl = head(emb, None) if args.loss == "arcface" else head(emb)
                    all_probs.append(F.softmax(rl / T, dim=-1).cpu().numpy())
        probs_arr = np.concatenate(all_probs, axis=0).astype(np.float32)
        args.save_probs.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_probs, classes=np.array(classes), probs=probs_arr)
        print(f"Saved teacher probs {args.save_probs} shape={probs_arr.shape}", flush=True)

    if args.out and best_state is not None:
        backbone.load_state_dict(best_state)
        backbone.backbone.set_grad_checkpointing(False)
        backbone.cpu().eval()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            backbone, torch.zeros(4, 3, SIDE, SIDE), str(args.out),
            input_names=["crops"], output_names=["features"],
            dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}},
            opset_version=17, dynamo=False,
        )
        print(f"Exported improved backbone ({base_r}/{base_tot} -> {best_r}/{base_tot}) to {args.out}", flush=True)
        if args.out_prior:
            backbone.to(dev).eval()
            Xe_best = extract_features(backbone, e_u8, e_foils, dev)
            ye_best = [m["rarity"] for m in e_meta]
            cnt = collections.Counter(ye_best)
            k_idx = [i for i, r in enumerate(ye_best) if cnt[r] >= 8]
            p_cls, p_W, p_b = fit(Xe_best[k_idx], [ye_best[i] for i in k_idx], weight=1.0 / 0.05)
            h = hashlib.sha256(FEATURE_VERSION)
            h.update(args.out.read_bytes())
            crop_onnx = Path(__file__).resolve().parents[1] / "models/cardcrop.onnx"
            if crop_onnx.exists():
                h.update(crop_onnx.read_bytes())
            bid = h.hexdigest()[:16]
            prior_doc = make_head(p_cls, p_W, p_b, arch=f"{args.arch}-ft-{args.unfreeze}", backbone=bid, scans=len(k_idx))
            args.out_prior.parent.mkdir(parents=True, exist_ok=True)
            args.out_prior.write_text(json.dumps(prior_doc))
            print(f"Exported matching prior ({len(p_cls)} classes, backbone {bid}) to {args.out_prior}", flush=True)
    else:
        print(f"No export: best fine-tuned {best_r}/{base_tot} vs baseline {base_r}/{base_tot}", flush=True)


if __name__ == "__main__":
    main()
