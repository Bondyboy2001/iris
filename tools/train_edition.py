"""Trains a tiny ~0.6 MB / ~1.5 ms RGB ONNX classifier (models/edition.onnx) that detects whether a straightened
card says "1st Edition" (or 1ª Edición / 1a Edizione / 1ª Edição / 1. Auflage) vs Unlimited / Limited Edition.

Trained on official Yugipedia -1E / -UE / -LE scans + synthetic multilingual edition crops, optionally real eBay crops
(--ebay) and the binder's own photos (--real, built by tools/eval_edition.py build). --folds first scores the binder
photos leak-free (5-fold, grouped by card name) and writes <name>_eval.json plus the out-of-fold probabilities to
<name>_oof.npz, which tools/eval_edition.py calibrate turns into hi_prob / lo_prob.

    python tools/train_edition.py ~/iris-train/edition --real real.npz --ebay ebay_edition.npz --folds --out edition.onnx
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cardcrop import CROP_MARGIN

H_HALF, W = 48, 192
H = H_HALF * 2  # 96x192 stacked (top half = under-art left, bottom half = passcode line left)
UPPER_BOX = (0.04, 0.64, 0.52, 0.78)
LOWER_BOX = (0.04, 0.885, 0.54, 0.985)

POS_STRINGS = [
    "1st Edition", "1st Edition", "1st Edition", "1st Edition",
    "1ST EDITION", "1ª Edición", "1ª Edición", "1a Edizione", "1ª Edição", "1. Auflage",
]
NEG_STRINGS = [
    "", "", "", "",
    "LIMITED EDITION", "LIMITED EDITION", "Limited Edition",
    "EDICIÓN LIMITADA", "Edición Limitada", "ÉDITION LIMITÉE", "LIMITIERTE AUFLAGE",
    "EDIZIONE LIMITATA", "DUEL TERMINAL", "SPEED DUEL", "NOT FOR SALE", "REPLICA",
]
FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/noto/NotoSerif-Medium.ttf",
    "/usr/share/fonts/noto/NotoSerif-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Medium.ttf",
    "/usr/share/fonts/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/gsfonts/NimbusRoman-Regular.otf",
    "/usr/share/fonts/gsfonts/NimbusSans-Regular.otf",
]


def edition_crop(card: Image.Image) -> np.ndarray:
    """Stacks the two left-side edition bands of a straightened card into one (96, 192, 3) RGB uint8 image."""
    rgb = card if card.mode == "RGB" else card.convert("RGB")
    w, h = rgb.size
    out = np.empty((H, W, 3), dtype=np.uint8)
    for i, (l, t, r, b) in enumerate((UPPER_BOX, LOWER_BOX)):
        crop = rgb.crop((round(l * w), round(t * h), round(r * w), round(b * h)))
        out[i * H_HALF:(i + 1) * H_HALF] = np.asarray(crop.resize((W, H_HALF), Image.Resampling.LANCZOS), dtype=np.uint8)
    return out


def pack_scans(scans_dir: Path, out_bin: Path) -> None:
    """Extracts (96, 192, 3) edition crops from official -1E / -UE / -LE scans into a compact JPEG-packed file."""
    entries: list[tuple[Path, int]] = []
    for p in sorted(scans_dir.glob("*.webp")):
        parts = p.stem.split("-")
        tags = set(parts[3:])
        if "1E" in tags:
            entries.append((p, 1))
        elif "UE" in tags or "LE" in tags:
            entries.append((p, 0))
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(struct.pack("<I", len(entries)))
        for p, label in entries:
            im = Image.open(p).convert("RGB")
            card = ImageOps.expand(im, round(im.width * CROP_MARGIN), fill=(40, 40, 40))
            crop = edition_crop(card)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            b = buf.tobytes()
            f.write(struct.pack("<BI", label, len(b)))
            f.write(b)
    pos = sum(l for _, l in entries)
    print(f"Packed {len(entries)} scans ({pos} 1E, {len(entries) - pos} UE/LE) -> {out_bin} ({out_bin.stat().st_size / 1e6:.1f} MB)")


def load_packed(bin_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with bin_path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        imgs = np.empty((n, H, W, 3), dtype=np.uint8)
        labels = np.empty(n, dtype=np.float32)
        for i in range(n):
            lbl, sz = struct.unpack("<BI", f.read(5))
            buf = np.frombuffer(f.read(sz), dtype=np.uint8)
            imgs[i] = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            labels[i] = float(lbl)
    return imgs, labels


def make_synthetic(count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    fonts = []
    for fp in FONT_PATHS:
        if Path(fp).exists():
            try:
                fonts.append({sz: ImageFont.truetype(fp, sz) for sz in range(9, 17)})
            except Exception:
                pass
    palettes = [
        (200, 152, 92), (218, 192, 118), (38, 146, 134), (176, 82, 132),
        (142, 94, 166), (226, 226, 224), (26, 26, 30), (28, 92, 162), (194, 168, 96),
    ]
    imgs = np.empty((count, H, W, 3), dtype=np.uint8)
    labels = np.empty(count, dtype=np.float32)
    np_rng = np.random.default_rng(seed)
    for i in range(count):
        pos = i % 2 == 0
        labels[i] = 1.0 if pos else 0.0
        base = np.clip(np.array(rng.choice(palettes), dtype=np.float32) + np_rng.uniform(-18, 18, 3), 8, 248)
        is_dark = float(base.mean()) < 95.0
        canvas = np.tile(base, (H, W, 1))
        noise = cv2.resize(np_rng.normal(0, rng.uniform(2, 10), (H // 4, W // 4, 3)).astype(np.float32), (W, H))
        canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
        # Subtle dark card rim on far left & bottom
        rim = int(rng.uniform(8, 20))
        canvas[:, :rim] = np.clip(np.full((H, rim, 3), rng.uniform(20, 75)), 0, 255).astype(np.uint8)
        canvas[H - int(rng.uniform(4, 12)):, :] = np.clip(np.full((1, 1, 3), rng.uniform(20, 75)), 0, 255).astype(np.uint8)

        ink_v = rng.randint(205, 252) if is_dark else rng.randint(8, 55)
        ink = (ink_v, ink_v, ink_v)
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_fam = rng.choice(fonts)
        passcode = f"{rng.randint(10000000, 99999999)}"
        if pos:
            txt = rng.choice(POS_STRINGS)
            in_lower = rng.random() < 0.45
            sz = rng.randint(10, 15)
            f = font_fam[sz]
            if in_lower:
                full = f"{passcode}  {txt}" if rng.random() < 0.85 else txt
                draw.text((rng.uniform(14, 28), H_HALF + rng.uniform(8, 24)), full, font=f, fill=(*ink, rng.randint(175, 255)))
            else:
                draw.text((rng.uniform(16, 40), rng.uniform(10, 26)), txt, font=f, fill=(*ink, rng.randint(175, 255)))
                if rng.random() < 0.8:
                    draw.text((rng.uniform(14, 28), H_HALF + rng.uniform(8, 24)), passcode, font=font_fam[rng.randint(9, 13)],
                              fill=(*ink, rng.randint(160, 245)))
        else:
            txt = rng.choice(NEG_STRINGS)
            sz = rng.randint(10, 14)
            f = font_fam[sz]
            if txt:
                if rng.random() < 0.5:
                    draw.text((rng.uniform(16, 36), rng.uniform(10, 26)), txt, font=f, fill=(*ink, rng.randint(170, 255)))
                else:
                    draw.text((rng.uniform(14, 26), H_HALF + rng.uniform(8, 24)), f"{passcode}  {txt}", font=f,
                              fill=(*ink, rng.randint(170, 255)))
            elif rng.random() < 0.85:
                draw.text((rng.uniform(14, 28), H_HALF + rng.uniform(8, 24)), passcode, font=f, fill=(*ink, rng.randint(160, 245)))
        base_rgba = Image.fromarray(canvas, "RGB").convert("RGBA")
        imgs[i] = np.asarray(Image.alpha_composite(base_rgba, overlay).convert("RGB"), dtype=np.uint8)
    return imgs, labels


class SEBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.Hardswish(),
        )
        mid = max(8, cin // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, mid, 1), nn.Hardswish(), nn.Conv2d(mid, cin, 1), nn.Hardsigmoid(),
        )
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = cin == cout and stride == 1
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = self.pw(y * self.se(y))
        return self.act(x + y if self.shortcut else y)


class EditionNet(nn.Module):
    """Tiny ~160k-weight RGB classifier (~0.65 MB ONNX, ~1.5 ms on 2 CPU threads)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.Hardswish(),  # 48x96
            SEBlock(24, 48, 2), SEBlock(48, 48),                                        # 24x48
            SEBlock(48, 96, 2), SEBlock(96, 96),                                        # 12x24
            SEBlock(96, 160, 2), SEBlock(160, 160),                                     # 6x12
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(320, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True)
        f = self.net((x - mean) / (std + 0.02))
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.head(pooled).squeeze(1)


@torch.no_grad()
def _jitter_band(half: torch.Tensor) -> torch.Tensor:
    """Applies independent mild affine jitter to a single (B, 3, H_HALF, W) edition band."""
    b, dev = half.shape[0], half.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(4.0)
    sx = 1.0 + (torch.rand(b, device=dev) * 2 - 1) * 0.08
    sy = 1.0 + (torch.rand(b, device=dev) * 2 - 1) * 0.12
    tx = (torch.rand(b, device=dev) * 2 - 1) * 0.07
    ty = (torch.rand(b, device=dev) * 2 - 1) * 0.12
    ca, sa = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([ca / sx, -sa / sy, tx], -1),
        torch.stack([sa / sx, ca / sy, ty], -1),
    ], 1)
    grid = F.affine_grid(theta, half.size(), align_corners=False)
    return F.grid_sample(half, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def gpu_augment(imgs: torch.Tensor) -> torch.Tensor:
    """Fast GPU photometric + independent-band shift/scale/blur/glare augmentation on (B, H, W, 3) uint8 -> (B, 3, H, W) float."""
    b, dev = imgs.shape[0], imgs.device
    x = imgs.permute(0, 3, 1, 2).float()
    # Independent affine jitter on upper and lower bands (real crop misalignment differs between card mid & bottom)
    x = torch.cat([_jitter_band(x[:, :, :H_HALF]), _jitter_band(x[:, :, H_HALF:])], dim=2)
    # Resolution loss on half the batch
    half = b // 2
    if half > 0:
        down = F.interpolate(x[:half], size=(H // 2, W // 2), mode="bilinear", antialias=True, align_corners=False)
        x = torch.cat([F.interpolate(down, size=(H, W), mode="bilinear", align_corners=False), x[half:]], dim=0)
    # Contrast, brightness, tint, glare bar, haze, noise
    col = lambda lo, hi: (torch.rand(b, 1, 1, 1, device=dev) * (hi - lo) + lo)
    tint = 1.0 + (torch.rand(b, 3, 1, 1, device=dev) * 2 - 1) * 0.14
    x = (x - 128.0) * col(0.55, 1.35) * tint + 128.0 + col(-35.0, 35.0)
    gy = torch.arange(H, device=dev, dtype=torch.float32)[None, None, :, None]
    gx = torch.arange(W, device=dev, dtype=torch.float32)[None, None, None]
    bar = (torch.rand(b, 1, 1, 1, device=dev) < 0.35).float()
    bang = col(0.0, math.pi)
    dist = (gx - col(0.0, W)) * torch.cos(bang) + (gy - col(0.0, H)) * torch.sin(bang)
    x = x + bar * col(35.0, 140.0) * torch.exp(-(dist ** 2) / (2.0 * col(6.0, 24.0) ** 2))
    haze = (torch.rand(b, 1, 1, 1, device=dev) < 0.35).float() * col(0.05, 0.30)
    x = x * (1.0 - haze) + 255.0 * haze
    return (x + torch.randn_like(x) * col(0.0, 9.0)).clamp(0.0, 255.0)


def _fold_of(card: str, folds: int = 5) -> int:
    return int(hashlib.md5(card.encode()).hexdigest(), 16) % folds


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Finds scalar temperature T > 0 minimising out-of-fold binary NLL for calibrated edition probabilities."""
    best_t, best_nll = 1.0, float("inf")
    y = labels.astype(np.float64)
    z = logits.astype(np.float64)
    for t in np.linspace(0.4, 3.0, 131):
        s = np.clip(z / t, -30.0, 30.0)
        nll = float(np.mean(np.logaddexp(0.0, s) - y * s))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


def _train_one(
    dev: torch.device,
    base_imgs: torch.Tensor,
    base_lbls: torch.Tensor,
    real_imgs: torch.Tensor | None,
    real_lbls: torch.Tensor | None,
    steps: int,
    batch: int,
    real_share: float,
    seed: int,
    ema_decay: float = 0.995,
    val_imgs: np.ndarray | None = None,
    val_lbls: np.ndarray | None = None,
) -> EditionNet:
    is_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    pos_idx = torch.where(base_lbls > 0.5)[0]
    neg_idx = torch.where(base_lbls <= 0.5)[0]
    r_pos = torch.where(real_lbls > 0.5)[0] if real_lbls is not None else None
    r_neg = torch.where(real_lbls <= 0.5)[0] if real_lbls is not None else None
    use_real = r_pos is not None and r_neg is not None and len(r_pos) > 0 and len(r_neg) > 0 and real_share > 0

    model = EditionNet().to(dev)
    ema = copy.deepcopy(model).eval() if ema_decay > 0 else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2, fused=is_cuda)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=steps, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()

    t0 = time.time()
    n_real_half = max(1, round(batch * real_share / 2)) if use_real else 0
    n_base_half = (batch - 2 * n_real_half) // 2
    best_nll, best_state = float("inf"), None
    for step in range(1, steps + 1):
        pi = pos_idx[torch.randint(0, len(pos_idx), (n_base_half,), device=dev)]
        ni = neg_idx[torch.randint(0, len(neg_idx), (n_base_half,), device=dev)]
        b_idx = torch.cat([pi, ni])
        batch_imgs = base_imgs[b_idx].to(dev) if not is_cuda else base_imgs[b_idx]
        y = base_lbls[b_idx]
        if use_real:
            rpi = r_pos[torch.randint(0, len(r_pos), (n_real_half,), device=dev)]
            rni = r_neg[torch.randint(0, len(r_neg), (n_real_half,), device=dev)]
            r_idx = torch.cat([rpi, rni])
            r_imgs = real_imgs[r_idx].to(dev) if not is_cuda else real_imgs[r_idx]
            batch_imgs = torch.cat([batch_imgs, r_imgs], dim=0)
            y = torch.cat([y, real_lbls[r_idx]], dim=0)
        perm = torch.randperm(len(y), device=dev)
        x = gpu_augment(batch_imgs[perm])
        y = y[perm]
        model.train()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=is_cuda):
            logits = model(x)
        loss = bce(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for ep, sp in zip(ema.parameters(), model.parameters()):
                    ep.lerp_(sp, 1.0 - ema_decay)
                for eb, sb in zip(ema.buffers(), model.buffers()):
                    eb.copy_(sb)
        if step % 500 == 0 or step == steps:
            msg = f"  step {step:4d}/{steps} | loss {loss.item():.4f} | {time.time() - t0:.1f}s"
            eval_m = ema if ema is not None else model
            if val_imgs is not None and val_lbls is not None and len(val_imgs) > 0:
                vl = _logits(eval_m, val_imgs, dev)
                nll = float(np.mean(np.logaddexp(0.0, np.clip(vl, -30, 30)) - val_lbls * np.clip(vl, -30, 30)))
                msg += f" | val_nll {nll:.4f}"
                if nll < best_nll:
                    best_nll = nll
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
            print(msg, flush=True)
    out_m = ema if ema is not None else model
    if best_state is not None:
        out_m.load_state_dict(best_state)
    return out_m


@torch.no_grad()
def _logits(model: EditionNet, imgs: np.ndarray, dev: torch.device) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float()
    out = []
    for i in range(0, len(x), 256):
        out.append(model(x[i:i + 256].to(dev)).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _score(model: EditionNet, imgs: np.ndarray, dev: torch.device, temp: float = 1.0) -> np.ndarray:
    z = np.clip(_logits(model, imgs, dev) / temp, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--pack-scans", type=Path, help="pack official -1E/-UE/-LE scans into workdir/scans.bin and exit")
    ap.add_argument("--out", type=Path, default=Path("models/edition.onnx"))
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--synth", type=int, default=16000)
    ap.add_argument("--real", type=Path, help="npz of real binder edition crops (imgs, labels, cards, photos)")
    ap.add_argument("--ebay", type=Path, help="optional npz of real eBay edition crops (imgs, labels) added to base pool")
    ap.add_argument("--real-share", type=float, default=0.20, help="fraction of each batch drawn from real binder crops")
    ap.add_argument("--folds", action="store_true", help="5-fold card-grouped CV on --real, then train final model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="folds", help="prefix of the --folds outputs in workdir")
    args = ap.parse_args()

    work = args.workdir.expanduser()
    if args.pack_scans:
        pack_scans(args.pack_scans.expanduser(), work / "scans.bin")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    scan_imgs, scan_lbls = load_packed(work / "scans.bin")
    synth_imgs, synth_lbls = make_synthetic(args.synth, seed=args.seed)
    base_parts_i = [scan_imgs, synth_imgs]
    base_parts_l = [scan_lbls, synth_lbls]
    if args.ebay:
        eb = np.load(args.ebay.expanduser(), allow_pickle=False)
        base_parts_i.append(eb["imgs"])
        base_parts_l.append(eb["labels"].astype(np.float32))
        print(f"Loaded {len(eb['imgs'])} real eBay edition crops ({int(eb['labels'].sum())} 1E)", flush=True)
    print(f"Loaded {len(scan_imgs)} real scans + {len(synth_imgs)} synthetic on {dev}", flush=True)

    base_imgs = torch.from_numpy(np.concatenate(base_parts_i, axis=0)).to(dev if is_cuda else "cpu")
    base_lbls = torch.from_numpy(np.concatenate(base_parts_l, axis=0)).to(dev)

    real_np = np.load(args.real.expanduser(), allow_pickle=False) if args.real else None
    if real_np is not None:
        r_imgs_np = real_np["imgs"]
        r_lbls_np = real_np["labels"].astype(np.float32)
        r_cards = [str(c) for c in real_np["cards"].tolist()]
        r_photos = [str(p) for p in real_np["photos"].tolist()]
        print(f"Loaded {len(r_imgs_np)} real binder crops ({int(r_lbls_np.sum())} 1E, {len(r_lbls_np) - int(r_lbls_np.sum())} UE)", flush=True)

    if args.folds and real_np is not None:
        oof_logits = np.zeros(len(r_imgs_np), dtype=np.float32)
        folds = np.array([_fold_of(c) for c in r_cards])
        for k in range(5):
            tr = folds != k
            te = folds == k
            print(f"=== Fold {k}/5 (train {tr.sum()}, test {te.sum()}) ===", flush=True)
            tr_imgs = torch.from_numpy(r_imgs_np[tr]).to(dev if is_cuda else "cpu")
            tr_lbls = torch.from_numpy(r_lbls_np[tr]).to(dev)
            m = _train_one(dev, base_imgs, base_lbls, tr_imgs, tr_lbls, args.steps, args.batch, args.real_share,
                           args.seed + k, val_imgs=r_imgs_np[te], val_lbls=r_lbls_np[te])
            oof_logits[te] = _logits(m, r_imgs_np[te], dev)
        temp = fit_temperature(oof_logits, r_lbls_np)
        probs = (1.0 / (1.0 + np.exp(-np.clip(oof_logits / temp, -30.0, 30.0)))).astype(np.float32)
        pos_probs = probs[r_lbls_np > 0.5]
        neg_probs = probs[r_lbls_np <= 0.5]
        acc = float(((probs >= 0.5) == (r_lbls_np > 0.5)).mean())
        max_neg = float(neg_probs.max())
        min_pos = float(pos_probs.min())
        hi = min(0.995, round(max_neg + 0.01, 4)) if max_neg < 0.99 else 0.995
        lo = max(0.005, round(min_pos - 0.01, 4)) if min_pos > 0.01 else 0.005
        fast_pos = int((pos_probs >= hi).sum())
        fast_neg = int((neg_probs <= lo).sum())
        fp = int((neg_probs >= hi).sum())
        fn = int((pos_probs <= lo).sum())
        print(f"5-fold held-out (temp={temp}): acc={acc:.4f} ({int(((probs >= 0.5) == (r_lbls_np > 0.5)).sum())}/{len(probs)})")
        print(f"  max_neg={max_neg:.4f}, min_pos={min_pos:.4f}")
        print(f"  safe thresholds hi={hi}, lo={lo} -> fast_skip={fast_pos + fast_neg}/{len(probs)} (fp={fp}, fn={fn})")
        for hi_t, lo_t in ((0.98, 0.02), (0.95, 0.05), (0.90, 0.10), (0.85, 0.15)):
            f_ok = int((pos_probs >= hi_t).sum() + (neg_probs <= lo_t).sum())
            f_fp = int((neg_probs >= hi_t).sum())
            f_fn = int((pos_probs <= lo_t).sum())
            print(f"  at ({hi_t}, {lo_t}): fast_skip={f_ok}/{len(probs)}, fp={f_fp}, fn={f_fn}")
        misses = sorted(
            [(abs(float(probs[i]) - float(r_lbls_np[i])), r_photos[i], int(r_lbls_np[i]), round(float(probs[i]), 4))
             for i in range(len(probs))],
            reverse=True,
        )
        print("  worst 10 held-out:", misses[:10])
        np.savez(work / f"{args.name}_oof.npz", probs=probs, logits=oof_logits, temp=np.array(temp),
                 labels=r_lbls_np, photos=np.array(r_photos), cards=np.array(r_cards))
        (work / f"{args.name}_eval.json").write_text(json.dumps({
            "photos": len(probs), "acc": acc, "temp": temp, "max_neg": max_neg, "min_pos": min_pos,
            "hi": hi, "lo": lo, "fast_skip": fast_pos + fast_neg, "fp": fp, "fn": fn,
            "worst": misses[:15],
        }, indent=2))

    tr_imgs = torch.from_numpy(r_imgs_np).to(dev if is_cuda else "cpu") if real_np is not None else None
    tr_lbls = torch.from_numpy(r_lbls_np).to(dev) if real_np is not None else None
    print("=== Final model ===", flush=True)
    model = _train_one(dev, base_imgs, base_lbls, tr_imgs, tr_lbls, args.steps, args.batch, args.real_share, args.seed)

    model.cpu().eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, H, W), str(args.out),
                      input_names=["bands"], output_names=["logit"],
                      dynamic_axes={"bands": {0: "n"}, "logit": {0: "n"}}, opset_version=17, dynamo=False)
    print(f"Exported {args.out} ({args.out.stat().st_size / 1e6:.2f} MB), {sum(p.numel() for p in model.parameters())} weights")


if __name__ == "__main__":
    main()
