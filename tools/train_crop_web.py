"""Trains the browser's small card finder (models/cardcrop-web.onnx) to copy the full one (models/cardcrop.onnx).

The full model takes 1,413 million multiplications a photo, most of a quick scan's wait. This one takes under a tenth of
that. Only the quick read in the browser uses it: the server still straightens saved photos with the full model, and
reads any card the browser isn't sure of. Compare them with rust/iris-scan/examples/eval.rs.

Labels come from the full model, on the binder's photos and any other card photos given; synthetic composites
(tools/train_crop.py) have exact corners. Fold 0 of the binder is never trained on.

    uv run --with torch --with timm --with onnx python tools/train_crop_web.py ~/iris-train/live --photos ~/iris-train/ebay --scans ~/iris-train/calib_scans
"""

import argparse
import copy
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import onnxrun
from app.cardcrop import ML_MIN_PROB, _valid_ml_quad
from tools.eval_crop import predict
from tools.train_crop import (EVAL_FOLD, IMG_SIZE, REAL_SIZE, SCAN_THUMB, VAL_FOLD, CropDataset, canonical_quad,
                              decode_small, dsnt_js_loss, evaluate, flatten, fold, inward_corner_weights, label_photos,
                              quad_geom_loss, wing_loss)

ROOT = Path(__file__).resolve().parents[1]


def block(c_in: int, c_out: int, k: int = 5) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_in, k, padding=k // 2, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
                         nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class SmallCornerNet(nn.Module):
    """The full model's (1, 3, 256, 256) -> (1, 9) shape: a heatmap per corner, read as its average position."""

    def __init__(self, pretrained: bool = True, width: int = 48):
        super().__init__()
        self.backbone = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=pretrained, features_only=True,
                                          out_indices=(1, 2, 3, 4))
        chans = self.backbone.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width)) for c in chans)
        self.mix = nn.ModuleList(block(width, width) for _ in chans[:-1])
        self.head = nn.Sequential(block(width, width), nn.Conv2d(width, 4, 1))
        self.has_card = nn.Linear(chans[-1], 1)
        n = IMG_SIZE // 4
        at = (torch.arange(n) + 0.5) / n
        self.register_buffer("grid_x", at.view(1, 1, 1, n))
        self.register_buffer("grid_y", at.view(1, 1, n, 1))

    def forward_with_prob(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        y = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            y = self.mix[i](nn.functional.interpolate(y, scale_factor=2.0, mode="nearest") + self.lateral[i](feats[i]))
        maps = self.head(y)
        b, k, h, w = maps.shape
        prob = torch.softmax(maps.reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
        xy = torch.stack([(prob * self.grid_x).sum(dim=(2, 3)), (prob * self.grid_y).sum(dim=(2, 3))], dim=-1)
        return torch.cat([xy.reshape(b, 8), self.has_card(feats[-1].mean(dim=(2, 3)))], dim=1), prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_prob(x)[0]


def small(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    im.thumbnail((REAL_SIZE, REAL_SIZE))
    return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--photos", type=Path, nargs="*", default=[], help="folders of other card photos")
    ap.add_argument("--scans", type=Path, required=True, help="official card scans for the composites")
    ap.add_argument("--out", type=Path, default=ROOT / "models/cardcrop-web.onnx")
    ap.add_argument("--cache", type=Path, help="keep the classical labels here between runs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--real-frac", type=float, default=0.55)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    full = onnxrun.session(ROOT / "models/cardcrop.onnx", 6)

    def label(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        pts, prob, *_ = predict(full, rgb)
        quad = _valid_ml_quad(pts, rgb.shape[1], rgb.shape[0]) if prob >= ML_MIN_PROB else None
        return None if quad is None else (rgb, canonical_quad(quad))

    train, val = [], []
    for rec in label_photos(args.data.expanduser(), args.cache):
        if fold(rec["copy"]) != EVAL_FOLD and (item := label(decode_small(rec))):
            (val if fold(rec["copy"]) == VAL_FOLD else train).append(item)
    scans = [cv2.resize(small(p), SCAN_THUMB) for p in sorted(args.scans.expanduser().glob("*.webp"))]
    scans += [flatten(rgb, quad) for rgb, quad in random.sample(train, min(400, len(train)))]
    binder = len(train)
    for folder in args.photos:
        train += filter(None, (label(small(p)) for p in sorted(folder.expanduser().rglob("*.jpg"))))
    print(f"{binder} binder photos, {len(train) - binder} others, {len(val)} to pick the best epoch, {len(scans)} scans", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = SmallCornerNet().to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    per_epoch = args.samples // args.batch
    steps = args.epochs * per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, start, step, first = 1e9, None, time.time(), 0, 1
    saved = args.out.with_suffix(".pt")
    if saved.exists():
        state = torch.load(saved, map_location=dev)
        for part, name in ((model, "model"), (ema, "ema"), (opt, "opt"), (sched, "sched")):
            part.load_state_dict(state[name])
        best, best_state, step = state["best"], state["best_state"], state["step"]
        first = step // per_epoch + 1
        print(f"carrying on from epoch {first}", flush=True)
    # One loader for the whole run: starting its workers takes longer than an epoch's photos.
    batches = iter(DataLoader(CropDataset(scans, train, length=(steps - step) * args.batch, seed=step, real_frac=args.real_frac),
                              batch_size=args.batch, num_workers=args.workers))
    for epoch in range(first, args.epochs + 1):
        model.train()
        total = 0.0
        for _ in range(per_epoch):
            x, q, has = (t.to(dev) for t in next(batches))
            out, prob = model.forward_with_prob(x)
            points = wing_loss(out[:, :8], q) * inward_corner_weights(out[:, :8], q) * has[:, None]
            loss = (bce(out[:, 8], has) + 25.0 * points.sum() / (has.sum() * 8 + 1e-6)
                    + 1.5 * dsnt_js_loss(prob, q, model.grid_x, model.grid_y, has) + 0.4 * quad_geom_loss(out[:, :8], has))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                share = max(0.005, 9 / (step + 9))  # Forgets the untrained start quickly.
                for slow, fast in zip(ema.state_dict().values(), model.state_dict().values()):
                    slow.lerp_(fast, share) if slow.is_floating_point() else slow.copy_(fast)
            total += float(loss.detach())
        err, _ = evaluate(ema, val, dev)
        if err < best:
            best, best_state = err, {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        print(f"epoch {epoch}/{args.epochs}  loss {total / per_epoch:.4f}  corners {err:.2f}px of 256 from the full "
              f"model's  {time.time() - start:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "best_state": best_state, "step": step}, saved)

    model.load_state_dict(best_state)
    torch.onnx.export(model.cpu().eval(), (torch.zeros(1, 3, IMG_SIZE, IMG_SIZE),), str(args.out), input_names=["image"],
                      output_names=["corners"], opset_version=17, dynamo=False)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, {best:.2f}px of 256 from the full model")
    saved.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
