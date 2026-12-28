"""INT8-quantizes `models/rarity.onnx` using fast Static QDQ INT8
(default, calibrated on real card crops with Percentile calibration, keeping depthwise & stem convs FP32)
or dynamic per-channel QUInt8, benchmarks before/after latency & embedding cosine similarity, and for rarity
refits `models/rarity-prior.json` + `models/rarity.json` using batched extraction.

    uv run --with onnx --with sympy python tools/quantize_rarity.py ~/iris-train --mode static --dry-run
    uv run --with onnx --with sympy python tools/quantize_rarity.py ~/iris-train --mode static --apply
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import artmatch, onnxrun, raritylearn, rarityread


def iter_pack(bin_path: Path, meta_path: Path, limit: int = 0):
    """Streams (PIL RGB image, foil_vec, meta) from a packed .bin/.json without loading all images into RAM."""
    meta = json.loads(meta_path.read_text())
    with bin_path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        assert n == len(meta)
        take = min(n, limit) if limit else n
        for i in range(take):
            sz = struct.unpack("<I", f.read(4))[0]
            jpg = np.frombuffer(f.read(sz), dtype=np.uint8)
            bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            foil = np.frombuffer(f.read(rarityread.FOIL_DIM * 4), dtype=np.float32).copy()
            yield im, foil, meta[i]


def exclude_depthwise_and_stem(model_path: Path) -> list[str]:
    m = onnx.load(str(model_path))
    exclude = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            group = next((a.i for a in node.attribute if a.name == "group"), 1)
            if group > 1 or "stem" in node.name:
                exclude.append(node.name)
    return exclude


class _CropCalibrationReader(CalibrationDataReader):
    """Feeds real card crop batches to `quantize_static` for Percentile/MinMax activation calibration."""

    def __init__(self, batches: list[np.ndarray], input_name: str = "crops"):
        self._iter = iter({input_name: b} for b in batches)

    def get_next(self):
        return next(self._iter, None)


def _calibration_batches(train_dir: Path, max_crops: int = 256, batch_size: int = 16) -> list[np.ndarray]:
    """Collects real normalised (B, 3, 224, 224) crop batches for static QDQ calibration."""
    crops_list: list[np.ndarray] = []
    if (train_dir / "rarity_ft/binder.bin").exists():
        for im, _, _ in iter_pack(train_dir / "rarity_ft/binder.bin", train_dir / "rarity_ft/binder.json", limit=max_crops // 4):
            crops_list.append(rarityread.crops(im))
    else:
        # Fallback: use official scans from data/large700 if present in the repo.
        scans = sorted((Path(__file__).resolve().parents[1] / "data/large700").glob("*.webp"))
        for p in scans[: max(1, max_crops // 4)]:
            with Image.open(p) as im:
                crops_list.append(rarityread.crops(im.convert("RGB")))
    if not crops_list:
        raise SystemExit("No calibration images found (need ~/iris-train or data/large700).")
    all_crops = np.concatenate(crops_list, axis=0)[:max_crops]
    return [np.ascontiguousarray(all_crops[i : i + batch_size]) for i in range(0, len(all_crops), batch_size)]


def extract_batched(model_path: Path, bin_path: Path, meta_path: Path, batch_cards: int = 16, limit: int = 0, threads: int = 4):
    """Batched CPU feature extraction (4*batch_cards crops per ORT call) — 3–5× faster than per-image Pool."""
    sess = onnxrun.session(model_path, threads)
    feats: list[np.ndarray] = []
    metas: list[dict] = []
    buf_crops: list[np.ndarray] = []
    buf_foils: list[np.ndarray] = []

    def flush() -> None:
        if not buf_crops:
            return
        batch = np.concatenate(buf_crops, axis=0)
        raw = sess.run(None, {"crops": batch})[0].reshape(len(buf_crops), 4, -1)
        normed = raw / (np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)
        flat = normed.reshape(len(buf_crops), -1)
        foils = np.stack(buf_foils)
        feats.append(np.concatenate([flat, foils], axis=1).astype(np.float32))
        buf_crops.clear()
        buf_foils.clear()

    for im, foil, m in iter_pack(bin_path, meta_path, limit=limit):
        buf_crops.append(rarityread.crops(im))
        buf_foils.append(foil)
        metas.append(m)
        if len(buf_crops) >= batch_cards:
            flush()
    flush()
    return np.concatenate(feats, axis=0), metas


def benchmark_pair(orig_path: Path, quant_path: Path, probe: np.ndarray, threads: int = 2, runs: int = 7) -> dict:
    """Measures median latency (ms) and feature cosine similarity between original and quantized ONNX models."""
    s0 = onnxrun.session(orig_path, threads)
    s1 = onnxrun.session(quant_path, threads)
    s0.run(None, {"crops": probe})
    s1.run(None, {"crops": probe})
    t0, t1 = [], []
    for _ in range(runs):
        a = time.perf_counter()
        y0 = s0.run(None, {"crops": probe})[0]
        t0.append((time.perf_counter() - a) * 1000.0)
        b = time.perf_counter()
        y1 = s1.run(None, {"crops": probe})[0]
        t1.append((time.perf_counter() - b) * 1000.0)
    n0 = y0 / (np.linalg.norm(y0, axis=-1, keepdims=True) + 1e-8)
    n1 = y1 / (np.linalg.norm(y1, axis=-1, keepdims=True) + 1e-8)
    cos = float((n0 * n1).sum(axis=-1).mean())
    return {
        "orig_mb": round(orig_path.stat().st_size / 1e6, 2),
        "quant_mb": round(quant_path.stat().st_size / 1e6, 2),
        "orig_ms": round(statistics.median(t0), 1),
        "quant_ms": round(statistics.median(t1), 1),
        "cosine_sim": round(cos, 5),
    }


def quantize_onnx(
    src: Path,
    dst: Path,
    mode: str,
    calib_batches: list[np.ndarray] | None = None,
    calib_method: str = "percentile",
    input_name: str = "crops",
) -> None:
    """Runs shape-inference pre-processing and static QDQ or dynamic per-channel INT8 quantization."""
    prep = dst.with_suffix(".prep.onnx")
    quant_pre_process(str(src), str(prep))
    exclude = exclude_depthwise_and_stem(prep)
    if mode == "static":
        if not calib_batches:
            raise ValueError("Static QDQ quantization requires calibration batches.")
        method_map = {
            "percentile": CalibrationMethod.Percentile,
            "entropy": CalibrationMethod.Entropy,
            "minmax": CalibrationMethod.MinMax,
        }
        cm = method_map[calib_method]
        extra = {"CalibPercentile": 99.95} if calib_method == "percentile" else None
        quantize_static(
            str(prep),
            str(dst),
            calibration_data_reader=_CropCalibrationReader(calib_batches, input_name=input_name),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=cm,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            nodes_to_exclude=exclude,
            extra_options=extra,
        )
    else:
        quantize_dynamic(
            str(prep),
            str(dst),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=exclude,
        )
    prep.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train_dir", type=Path, help="e.g. ~/iris-train")
    ap.add_argument("--model", choices=("rarity", "cardcrop", "numread"), default="rarity")
    ap.add_argument("--src", type=Path, default=None, help="Source FP32 ONNX (defaults to models/<model>.onnx)")
    ap.add_argument("--mode", choices=("static", "dynamic"), default="static", help="Quantization mode (static QDQ recommended)")
    ap.add_argument("--calib-method", choices=("percentile", "entropy", "minmax"), default="percentile",
                    help="Activation calibration method for static QDQ (percentile avoids glare outliers)")
    ap.add_argument("--calib-crops", type=int, default=96, help="Number of real card crops for static calibration")
    ap.add_argument("--batch-size", type=int, default=16, help="Cards per ONNX batch during feature extraction")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for extraction")
    ap.add_argument("--ebay-limit", type=int, default=0, help="Optional cap on eBay photos for quick testing")
    ap.add_argument("--apply", action="store_true", help="Overwrite models/<model>.onnx (and rarity heads)")
    ap.add_argument("--dry-run", action="store_true", help="Alias for not passing --apply")
    args = ap.parse_args()

    train_dir = args.train_dir.expanduser()
    model_dir = rarityread.MODEL_DIR
    name_map = {
        "rarity": rarityread.BACKBONE,
        "cardcrop": "cardcrop.onnx",
        "numread": "numread.onnx",
    }
    target_name = name_map[args.model]
    src = args.src.expanduser() if args.src else (model_dir / target_name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        quant = tmp_dir / target_name
        # cardcrop & numread use dynamic per-channel INT8 (safe for DSNT coords & BiLSTM/CTC logits).
        eff_mode = "dynamic" if args.model in ("cardcrop", "numread") else args.mode
        calib = _calibration_batches(train_dir, max_crops=args.calib_crops) if eff_mode == "static" else None
        t_q = time.time()
        quantize_onnx(src, quant, mode=eff_mode, calib_batches=calib, calib_method=args.calib_method)
        print(f"Quantized ({eff_mode}, calib={args.calib_method}) in {time.time() - t_q:.1f}s", flush=True)

        if args.model in ("cardcrop", "numread"):
            print(f"{target_name}: {src.stat().st_size / 1e6:.2f} MB -> {quant.stat().st_size / 1e6:.2f} MB", flush=True)
            if args.apply and not args.dry_run:
                shutil.copy(quant, model_dir / target_name)
                print(f"Wrote {model_dir / target_name}", flush=True)
            return

        probe_n = 4
        probe = calib[0][:probe_n] if calib else np.random.randn(probe_n, 3, rarityread.SIDE, rarityread.SIDE).astype(np.float32)
        bench = benchmark_pair(src, quant, probe, threads=rarityread.THREADS)
        print(
            f"Benchmark ({probe_n} crops, {rarityread.THREADS} threads): "
            f"{bench['orig_mb']} MB -> {bench['quant_mb']} MB | "
            f"{bench['orig_ms']} ms -> {bench['quant_ms']} ms | "
            f"cosine_sim={bench['cosine_sim']}",
            flush=True,
        )

        if (model_dir / "cardcrop.onnx").exists():
            shutil.copy(model_dir / "cardcrop.onnx", tmp_dir / "cardcrop.onnx")
        new_bb = rarityread.backbone_id(tmp_dir)
        print(f"New rarity backbone_id: {new_bb}", flush=True)

        t0 = time.time()
        Xb, binder_meta = extract_batched(
            quant, train_dir / "rarity_ft/binder.bin", train_dir / "rarity_ft/binder.json",
            batch_cards=args.batch_size, threads=args.threads,
        )
        print(f"Extracted {len(Xb)} binder features in {time.time() - t0:.1f}s", flush=True)

        art = artmatch.ArtIndex()
        if art.embedder is not None and art.embedder.startswith("art:"):
            print("ArtIndex lives on the decoupled art.onnx: agreement is unaffected by rarity quantization, skipped",
                  flush=True)
        else:
            art_vecs = np.stack([rarityread.RarityModel.art_vector(x) for x in Xb])
            agree = art.agree_many(art_vecs, [m["card"] for m in binder_meta])
            print(f"ArtIndex agreement: {agree.sum()}/{len(agree)} ({agree.mean() * 100:.2f}%)", flush=True)

        t1 = time.time()
        Xe, ebay_meta = extract_batched(
            quant, train_dir / "rarity_ft/ebay_v2.bin", train_dir / "rarity_ft/ebay_v2.json",
            batch_cards=args.batch_size, limit=args.ebay_limit, threads=args.threads,
        )
        print(f"Extracted {len(Xe)} eBay features in {time.time() - t1:.1f}s", flush=True)

        ye = [m["rarity"] for m in ebay_meta]
        counts = collections.Counter(ye)
        keep = [i for i, r in enumerate(ye) if counts[r] >= 8]
        prior = raritylearn.fit(Xe[keep], [ye[i] for i in keep], weight=1.0 / 0.05)

        r_np, tot, _ = raritylearn.held_out(Xb, binder_meta, prior=None)
        r_pr, tot, misses = raritylearn.held_out(Xb, binder_meta, prior=prior)
        print(f"held_out(no prior)={r_np}/{tot} ({r_np / tot * 100:.2f}%) | held_out(+ebay prior)={r_pr}/{tot} ({r_pr / tot * 100:.2f}%)", flush=True)
        if misses:
            print("  misses:", [(m["photo"], f"{m['rarity']}->{m['guess']}") for m in misses], flush=True)

        if args.apply and not args.dry_run:
            prior_doc = raritylearn.head(*prior, backbone=new_bb)
            yb = [m["rarity"] for m in binder_meta]
            full_head = raritylearn.fit(Xb, yb, prior=prior)
            head_doc = raritylearn.head(*full_head, backbone=new_bb)
            shutil.copy(quant, model_dir / rarityread.BACKBONE)
            (model_dir / raritylearn.PRIOR).write_text(json.dumps(prior_doc))
            (model_dir / rarityread.HEAD).write_text(json.dumps(head_doc))
            print(f"Wrote quantized {rarityread.BACKBONE}, {raritylearn.PRIOR}, and {raritylearn.HEAD} to {model_dir}", flush=True)


if __name__ == "__main__":
    main()
