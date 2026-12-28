"""Distills the heavy DINOv2/DINOv3-Small artwork embedder (art.onnx, 24.6 MB) into a fast ~5 MB
ConvNeXtV2-Atto / MobileNetV4 student with glare-invariant augmentation + binder photo InfoNCE,
Static QDQ INT8 quantization, and scalar-quantized int8 artindex.npz (~5 MB).

Preserves the exact ONNX I/O contract: crops (n, 3, 224, 224) -> features (n, 384).

    python tools/distill_art.py ~/iris-train --scans ~/iris-train/large700 --steps 2500 --out models/art.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import timm
import torch
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageOps
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.artmatch import INDEX_FILE
from app.cardcrop import CROP_MARGIN, best_view, card_or_area
from app.ml import MEAN, MODEL_DIR, REGIONS, SIDE, STD, crops
from app.photos import ORIGINALS_DIR, PHOTOS_DIR, decode_photo


class ArtStudent(nn.Module):
    """Lightweight CNN student with GeM + avg pooling projected to 384-d."""

    def __init__(self, arch: str = "convnextv2_atto.fcmae_ft_in1k", out_dim: int = 384, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        in_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        if feat.ndim == 4:
            gem = feat.clamp_min(1e-6).pow(3.0).mean(dim=(2, 3)).pow(1.0 / 3.0)
            avg = feat.mean(dim=(2, 3))
            pooled = 0.5 * (gem + avg)
        else:
            pooled = self.backbone.forward_head(feat)
        out = self.head(pooled)
        return out / (out.norm(dim=-1, keepdim=True) + 1e-8)


def _gpu_glare_aug(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU sleeve-glare, color-cast, noise, and slight crop jitter on (B, 3, H, W) in [0, 1]."""
    b, _, h, w = x.shape
    dev = x.device
    # Random brightness/contrast/tint
    gain = torch.empty((b, 3, 1, 1), device=dev).uniform_(0.82, 1.18)
    bias = torch.empty((b, 3, 1, 1), device=dev).uniform_(-0.08, 0.08)
    out = (x * gain + bias).clamp(0.0, 1.0)
    # Random diagonal sleeve glare band on 65% of batch
    yy = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w)
    ang = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.0, 3.14159)
    off = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.7, 0.7)
    bw = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.06, 0.28)
    amp = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.12, 0.55) * (
        torch.rand((b, 1, 1, 1), device=dev) < 0.65
    ).float()
    dist = xx * torch.cos(ang) + yy * torch.sin(ang) - off
    glare = amp * torch.exp(-(dist * dist) / (2.0 * bw * bw))
    out = (out + glare).clamp(0.0, 1.0)
    # Slight Gaussian noise
    noise = torch.randn_like(out) * torch.empty((b, 1, 1, 1), device=dev).uniform_(0.0, 0.03)
    return (out + noise).clamp(0.0, 1.0)


def _art_crop_u8(card: Image.Image) -> np.ndarray:
    w, h = card.size
    l, t, r, b = REGIONS[1]
    crop = card.crop((round(l * w), round(t * h), round(r * w), round(b * h)))
    return np.asarray(crop.resize((SIDE, SIDE), Image.Resampling.BICUBIC), dtype=np.uint8).transpose(2, 0, 1)


def _load_scans(scan_dir: Path, limit: int = 0) -> tuple[np.ndarray, list[str]]:
    paths = sorted(scan_dir.glob("*.webp"))
    if limit > 0:
        paths = paths[:limit]
    arr = np.empty((len(paths), 3, SIDE, SIDE), dtype=np.uint8)
    stems: list[str] = []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            card = ImageOps.expand(rgb, round(rgb.width * CROP_MARGIN), fill=(40, 40, 40))
            arr[i] = _art_crop_u8(card)
        stems.append(p.stem)
    return arr, stems


def _quantize_static_cnn(fp32_path: Path, out_path: Path, calib_u8: np.ndarray) -> None:
    mean = MEAN.reshape(1, 3, 1, 1)
    std = STD.reshape(1, 3, 1, 1)
    batches = []
    for i in range(0, min(len(calib_u8), 256), 16):
        x = calib_u8[i : i + 16].astype(np.float32) / 255.0
        batches.append(np.ascontiguousarray(((x - mean) / std).astype(np.float32)))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter({"crops": b} for b in batches)

        def get_next(self):
            return next(self._it, None)

    prep = out_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=False)
    m = onnx.load(str(prep))
    exclude = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            group = next((a.i for a in node.attribute if a.name == "group"), 1)
            if group > 1 or "stem" in node.name:
                exclude.append(node.name)
    quantize_static(
        str(prep),
        str(out_path),
        Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.Percentile,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        nodes_to_exclude=exclude,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    prep.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path, help="Folder containing iris.db and photos/")
    ap.add_argument("--scans", type=Path, required=True, help="Directory of *.webp card scans (e.g. large700)")
    ap.add_argument("--teacher-arch", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--student-arch", default="convnextv2_atto.fcmae_ft_in1k")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--limit-scans", type=int, default=0)
    ap.add_argument("--out", type=Path, default=MODEL_DIR / "art.onnx")
    ap.add_argument("--int8-index", action="store_true", help="Also write scalar-quantized int8 artindex.npz")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev} | Teacher: {args.teacher_arch} -> Student: {args.student_arch}", flush=True)

    scans_u8, stems = _load_scans(args.scans, args.limit_scans)
    print(f"Loaded {len(scans_u8)} scan artwork crops", flush=True)

    mean_t = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    # Precompute teacher embeddings on clean scans
    teacher_bb = timm.create_model(args.teacher_arch, pretrained=True, num_classes=0).to(dev).eval()
    t_vecs = np.empty((len(scans_u8), 384), dtype=np.float32)
    with torch.no_grad(), torch.amp.autocast(dev.type, enabled=dev.type == "cuda"):
        for i in range(0, len(scans_u8), 128):
            x = torch.from_numpy(scans_u8[i : i + 128]).to(dev, dtype=torch.float32) / 255.0
            x = (x - mean_t) / std_t
            toks = teacher_bb.forward_features(x)
            n_pre = int(getattr(teacher_bb, "num_prefix_tokens", 1))
            cls_n = F.normalize(toks[:, 0].float(), dim=-1)
            pat_n = F.normalize(toks[:, n_pre:].mean(dim=1).float(), dim=-1)
            v = F.normalize(0.5 * (cls_n + pat_n), dim=-1)
            t_vecs[i : i + len(v)] = v.cpu().numpy()
    del teacher_bb
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    student = ArtStudent(args.student_arch, out_dim=384, pretrained=True).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")

    n_scans = len(scans_u8)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = np.random.randint(0, n_scans, size=args.batch)
        x_clean = torch.from_numpy(scans_u8[idx]).to(dev, dtype=torch.float32) / 255.0
        x_aug = _gpu_glare_aug(x_clean)
        x_clean_n = (x_clean - mean_t) / std_t
        x_aug_n = (x_aug - mean_t) / std_t
        target = torch.from_numpy(t_vecs[idx]).to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, enabled=dev.type == "cuda"):
            z_clean = student(x_clean_n)
            z_aug = student(x_aug_n)
            # Cosine distillation on both clean and glare-augmented views + symmetric InfoNCE
            cos_loss = (1.0 - (z_clean * target).sum(dim=-1)).mean() + (1.0 - (z_aug * target).sum(dim=-1)).mean()
            logits = (z_aug @ z_clean.T) / 0.07
            labels = torch.arange(len(idx), device=dev)
            nce_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss = cos_loss + 0.15 * nce_loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 250 == 0 or step == args.steps:
            with torch.no_grad():
                cos_sim = (z_aug * target).sum(dim=-1).mean().item()
            print(f"step {step:4d}/{args.steps}  loss={loss.item():.4f}  aug_cos={cos_sim:.4f}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    student.eval().cpu()
    fp32_path = args.out.with_suffix(".fp32.onnx")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        student,
        torch.zeros(1, 3, SIDE, SIDE),
        str(fp32_path),
        input_names=["crops"],
        output_names=["features"],
        dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    _quantize_static_cnn(fp32_path, args.out, scans_u8)
    fp32_path.unlink(missing_ok=True)
    print(f"Exported quantized student -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.int8_index:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
        mean_np = MEAN.reshape(1, 3, 1, 1)
        std_np = STD.reshape(1, 3, 1, 1)
        db = sqlite3.connect(f"file:{args.data_dir / 'iris.db'}?mode=ro", uri=True)
        sys.path.insert(0, str(Path(__file__).resolve().parent / "numread"))
        from data import scan_titles
        tmap = scan_titles(db)
        vecs_list, titles_list = [], []
        for i in range(0, len(scans_u8), 64):
            x = ((scans_u8[i : i + 64].astype(np.float32) / 255.0 - mean_np) / std_np).astype(np.float32)
            v = sess.run(None, {"crops": x})[0]
            v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
            for j, row in enumerate(v):
                t = tmap.get(stems[i + j])
                if t:
                    vecs_list.append(row)
                    titles_list.append(t)
        vecs = np.stack(vecs_list, axis=0)
        # Scalar quantize unit vectors to int8 ([-127, 127]); ArtIndex L2-normalises on load
        scale = np.max(np.abs(vecs), axis=1, keepdims=True) + 1e-8
        vecs_i8 = np.clip(np.round(vecs / scale * 127.0), -127, 127).astype(np.int8)
        emb_id = "art:" + hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
        idx_path = args.out.parent / INDEX_FILE
        np.savez_compressed(idx_path, vectors=vecs_i8, titles=np.array(titles_list), embedder=np.array(emb_id))
        print(f"Wrote int8 {idx_path} ({idx_path.stat().st_size / 1e6:.2f} MB, {len(titles_list)} vectors)", flush=True)


if __name__ == "__main__":
    main()
