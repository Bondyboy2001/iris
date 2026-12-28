"""Trains a lightweight residual metric-learning adapter (384->384) on top of frozen models/art.onnx embeddings
to close the cosine-similarity gap between clean Yugipedia scans and glare/sleeved/foil phone photos.

Uses InfoNCE contrastive loss on (binder front photo, matching scan) pairs, split by card title so validation
measures true unseen-card retrieval, then appends the residual linear layer directly onto art.onnx (preserving
the exact INT8 DINOv2-Small backbone and (n, 3, 224, 224) -> (n, 384) ONNX I/O contract).

    uv run --with torch --with onnx python tools/finetune_art_adapter.py ~/iris-train --out models/art-adapted.onnx

After exporting, rebuild models/artindex.npz with tools/build_artindex.py so indexed scan vectors live in
the adapted space.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.artread import ART, ArtModel
from app.cardcrop import best_view, card_or_area
from app.photos import ORIGINALS_DIR, PHOTOS_DIR, decode_photo
from app.rarityread import MODEL_DIR


class ResidualAdapter(nn.Module):
    """Identity-initialised residual adapter: either linear (x + Wx + b) or 2-layer GELU MLP."""

    def __init__(self, dim: int, hidden: int = 0):
        super().__init__()
        self.hidden = hidden
        if hidden > 0:
            self.fc1 = nn.Linear(dim, hidden)
            self.fc2 = nn.Linear(hidden, dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            self.proj = nn.Linear(dim, dim)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(F.gelu(self.fc1(x))) if self.hidden > 0 else self.proj(x)
        return F.normalize(x + delta, dim=-1)


def _glare_augment_art(card: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Applies synthetic sleeve glare, colour cast, blur, and slight tilt to a scan for domain-bridging pairs."""
    import cv2

    arr = np.asarray(card.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Linear glare streak
    if rng.random() < 0.7:
        ang = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0.1 * w, 0.9 * w), rng.uniform(0.1 * h, 0.9 * h)
        dist = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        bw = rng.uniform(0.04 * w, 0.16 * w)
        arr += rng.uniform(35.0, 145.0) * np.exp(-(dist ** 2) / (2 * bw * bw))[:, :, None]
    # Soft haze + colour tint
    haze = rng.uniform(0.0, 0.22)
    tint = rng.uniform(0.88, 1.12, (1, 1, 3)).astype(np.float32)
    arr = arr * (1.0 - haze) * tint + 240.0 * haze + rng.normal(0, rng.uniform(1.0, 6.0), arr.shape)
    out = np.clip(arr, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 1.2)))
    return Image.fromarray(out)


def _sample_unique_title_batch(title_groups: list[list[int]], bs: int, rng: np.random.Generator) -> np.ndarray:
    """Samples one pair per distinct card title so identical cards never appear as false InfoNCE negatives."""
    k = min(bs, len(title_groups))
    chosen_groups = rng.choice(len(title_groups), size=k, replace=False)
    return np.array([title_groups[g][int(rng.integers(0, len(title_groups[g])))] for g in chosen_groups], dtype=np.int64)


def _mine_hard_negatives(sv: np.ndarray, titles: list[str], gallery: np.ndarray, gallery_titles: list[str],
                         top_m: int = 8) -> np.ndarray:
    """Precomputes top-M wrong-card nearest neighbours from the full 14.9k gallery for every training pair."""
    out = np.empty((len(sv), top_m), dtype=np.int64)
    g_titles = np.array(gallery_titles)
    for start in range(0, len(sv), 256):
        sims = sv[start:start + 256] @ gallery.T
        probe = min(len(gallery_titles), top_m + 12)
        cand = np.argpartition(-sims, probe - 1, axis=1)[:, :probe]
        for r, row in enumerate(cand):
            t = titles[start + r]
            order = row[np.argsort(-sims[r, row])]
            negs = [int(i) for i in order if g_titles[i] != t][:top_m]
            while len(negs) < top_m:
                negs.append(negs[-1] if negs else 0)
            out[start + r] = negs
    return out


def _load_pairs(data_dir: Path, model: ArtModel, model_dir: Path = MODEL_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Returns (photo_vecs, scan_vecs, card_titles) for binder copies whose card title is in artindex.npz."""
    from app.artmatch import ArtIndex

    index = ArtIndex(model_dir)
    db = sqlite3.connect(f"file:{data_dir / 'iris.db'}?mode=ro", uri=True)
    p_vecs, s_vecs, titles = [], [], []
    originals = data_dir / PHOTOS_DIR / ORIGINALS_DIR
    photos = data_dir / PHOTOS_DIR
    rows = db.execute(
        "SELECT p.front_photo, c.card_title FROM copies p "
        "JOIN cards c ON c.list_id = p.list_id AND c.number = p.number "
        "WHERE p.front_photo IS NOT NULL AND c.card_title IS NOT NULL"
    ).fetchall()
    for fname, title in rows:
        idxs = index._rows.get(title)
        pp = next((q for q in (originals / fname, photos / fname) if q.exists()), None)
        if idxs is None or len(idxs) == 0 or pp is None:
            continue
        try:
            photo = best_view(card_or_area(decode_photo(pp.read_bytes())))
            pv = model.features(photo)
        except Exception:
            continue
        # Match against the closest indexed prototype for this title (handles alt-arts cleanly).
        protos = index._vectors[idxs]
        best_proto = protos[int(np.argmax(protos @ pv))]
        p_vecs.append(pv)
        s_vecs.append(best_proto)
        titles.append(title)
    if not p_vecs:
        raise RuntimeError(f"No matching (photo, artindex) pairs found under {data_dir}")
    return np.stack(p_vecs).astype(np.float32), np.stack(s_vecs).astype(np.float32), titles


def _recall_at_k(pv: np.ndarray, sv: np.ndarray, titles: list[str]) -> tuple[float, float, float]:
    """Top-1 recall, top-5 recall, and mean positive cosine similarity against deduplicated scan gallery."""
    uniq: list[str] = []
    uniq_vecs: list[np.ndarray] = []
    seen: set[str] = set()
    for t, v in zip(titles, sv):
        if t not in seen:
            seen.add(t)
            uniq.append(t)
            uniq_vecs.append(v)
    gallery = np.stack(uniq_vecs)
    sims = pv @ gallery.T
    order = np.argsort(-sims, axis=1)
    r1 = float(np.mean([uniq[order[i, 0]] == titles[i] for i in range(len(titles))]))
    r5 = float(np.mean([titles[i] in {uniq[j] for j in order[i, :5]} for i in range(len(titles))]))
    pos = float(np.mean((pv * sv).sum(axis=1)))
    return r1, r5, pos


def append_adapter_to_onnx(
    src: Path,
    dst: Path,
    weights: tuple[np.ndarray, ...],
) -> None:
    """Appends either a linear residual adapter (W, b) or 2-layer GELU MLP (W1, b1, W2, b2) to art.onnx."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    orig_out = graph.output[0].name
    raw_name = f"{orig_out}_raw"
    base_name = f"{orig_out}_base"
    for node in graph.node:
        for i, o in enumerate(node.output):
            if o == orig_out:
                node.output[i] = raw_name

    # L2-normalise raw backbone embeddings first so ONNX matches ArtModel.embed() & adapter training inputs.
    graph.node.append(
        helper.make_node("LpNormalization", [raw_name], [base_name], axis=-1, p=2, name="ArtAdapterL2Norm")
    )

    if len(weights) == 2:
        weight, bias = weights
        graph.initializer.extend([
            numpy_helper.from_array(np.ascontiguousarray(weight.T.astype(np.float32)), name="art_adapter_wt"),
            numpy_helper.from_array(np.ascontiguousarray(bias.astype(np.float32)), name="art_adapter_b"),
        ])
        graph.node.extend([
            helper.make_node("MatMul", [base_name, "art_adapter_wt"], ["art_adapter_mm"], name="ArtAdapterMatMul"),
            helper.make_node("Add", ["art_adapter_mm", "art_adapter_b"], ["art_adapter_lin"], name="ArtAdapterBias"),
            helper.make_node("Add", [base_name, "art_adapter_lin"], [orig_out], name="ArtAdapterRes"),
        ])
    else:
        w1, b1, w2, b2 = weights
        inv_sqrt2 = np.array(1.0 / np.sqrt(2.0), dtype=np.float32)
        one = np.array(1.0, dtype=np.float32)
        half = np.array(0.5, dtype=np.float32)
        graph.initializer.extend([
            numpy_helper.from_array(np.ascontiguousarray(w1.T.astype(np.float32)), name="art_mlp_w1t"),
            numpy_helper.from_array(np.ascontiguousarray(b1.astype(np.float32)), name="art_mlp_b1"),
            numpy_helper.from_array(np.ascontiguousarray(w2.T.astype(np.float32)), name="art_mlp_w2t"),
            numpy_helper.from_array(np.ascontiguousarray(b2.astype(np.float32)), name="art_mlp_b2"),
            numpy_helper.from_array(inv_sqrt2, name="art_gelu_inv_sqrt2"),
            numpy_helper.from_array(one, name="art_gelu_one"),
            numpy_helper.from_array(half, name="art_gelu_half"),
        ])
        graph.node.extend([
            helper.make_node("MatMul", [base_name, "art_mlp_w1t"], ["art_mlp_mm1"], name="ArtMlpMatMul1"),
            helper.make_node("Add", ["art_mlp_mm1", "art_mlp_b1"], ["art_mlp_h1"], name="ArtMlpBias1"),
            # Exact opset-17 GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            helper.make_node("Mul", ["art_mlp_h1", "art_gelu_inv_sqrt2"], ["art_gelu_s"], name="ArtGeluScale"),
            helper.make_node("Erf", ["art_gelu_s"], ["art_gelu_e"], name="ArtGeluErf"),
            helper.make_node("Add", ["art_gelu_e", "art_gelu_one"], ["art_gelu_p"], name="ArtGeluAdd"),
            helper.make_node("Mul", ["art_mlp_h1", "art_gelu_p"], ["art_gelu_xp"], name="ArtGeluMul1"),
            helper.make_node("Mul", ["art_gelu_xp", "art_gelu_half"], ["art_mlp_act"], name="ArtGeluMul2"),
            helper.make_node("MatMul", ["art_mlp_act", "art_mlp_w2t"], ["art_mlp_mm2"], name="ArtMlpMatMul2"),
            helper.make_node("Add", ["art_mlp_mm2", "art_mlp_b2"], ["art_mlp_out"], name="ArtMlpBias2"),
            helper.make_node("Add", [base_name, "art_mlp_out"], [orig_out], name="ArtMlpRes"),
        ])
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--src", type=Path, default=MODEL_DIR / ART)
    ap.add_argument("--out", type=Path, default=MODEL_DIR / ART)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--mlp-hidden", type=int, default=512, help="hidden width of residual MLP (0 = linear residual)")
    ap.add_argument("--hard-negs", type=int, default=8, help="gallery hard negatives per anchor (0 to disable)")
    ap.add_argument("--synth-scans", type=int, default=0, help="extra glare-augmented scan pairs from data/numread/scans")
    args = ap.parse_args()

    from app.artmatch import ArtIndex

    art = ArtModel(args.src.parent)
    index = ArtIndex(args.src.parent)
    pv, sv, titles = _load_pairs(args.data.expanduser(), art, args.src.parent)

    fold = np.array([int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % 5 for t in titles])
    val_mask = fold == 0
    tr_mask = ~val_mask
    va_titles = [t for t, m in zip(titles, val_mask) if m]
    va_title_set = set(va_titles)

    p_tr_np, s_tr_np = pv[tr_mask], sv[tr_mask]
    tr_titles = [t for t, m in zip(titles, tr_mask) if m]

    if args.synth_scans > 0:
        from PIL import ImageOps
        from app.cardcrop import CROP_MARGIN
        sys.path.insert(0, str(Path(__file__).resolve().parent / "numread"))
        from data import scan_titles

        scans_dir = args.data.expanduser() / "numread" / "scans"
        db = sqlite3.connect(f"file:{args.data.expanduser() / 'iris.db'}?mode=ro", uri=True)
        st_map = scan_titles(db)
        rng_s = np.random.default_rng(0)
        cand_paths = sorted(scans_dir.glob("*.webp")) if scans_dir.exists() else []
        rng_s.shuffle(cand_paths)
        syn_p, syn_s, syn_t = [], [], []
        for sp in cand_paths:
            if len(syn_p) >= args.synth_scans:
                break
            t = st_map.get(sp.stem)
            if not t or t in va_title_set or t not in index._rows:
                continue
            try:
                raw = Image.open(sp).convert("RGB")
                card = ImageOps.expand(raw, round(raw.width * CROP_MARGIN), fill=(45, 45, 48))
                aug = _glare_augment_art(card, rng_s)
                pv_s = art.features(aug)
                protos = index._vectors[index._rows[t]]
                syn_p.append(pv_s)
                syn_s.append(protos[int(np.argmax(protos @ pv_s))])
                syn_t.append(t)
            except Exception:
                continue
        if syn_p:
            p_tr_np = np.concatenate([p_tr_np, np.stack(syn_p).astype(np.float32)], axis=0)
            s_tr_np = np.concatenate([s_tr_np, np.stack(syn_s).astype(np.float32)], axis=0)
            tr_titles.extend(syn_t)
            print(f"Added {len(syn_p)} synthetic glare/sleeve scan pairs", flush=True)

    print(f"Loaded pairs: train={len(tr_titles)} val={int(val_mask.sum())}", flush=True)
    r1_b, r5_b, pos_b = _recall_at_k(pv[val_mask], sv[val_mask], va_titles)
    print(f"Baseline val | R@1={r1_b:.3f} R@5={r5_b:.3f} mean_pos_cos={pos_b:.3f}", flush=True)

    # Group train rows by title so each batch contains strictly distinct card titles (zero false negatives).
    by_title: dict[str, list[int]] = {}
    for i, t in enumerate(tr_titles):
        by_title.setdefault(t, []).append(i)
    title_groups = list(by_title.values())

    gallery_t = torch.from_numpy(index._vectors.astype(np.float32))
    hard_idx = (
        _mine_hard_negatives(s_tr_np, tr_titles, index._vectors, index._titles, top_m=args.hard_negs)
        if args.hard_negs > 0 else None
    )

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    adapter = ResidualAdapter(pv.shape[1], hidden=args.mlp_hidden)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    p_tr = torch.from_numpy(p_tr_np)
    s_tr = torch.from_numpy(s_tr_np)
    p_va = torch.from_numpy(pv[val_mask])
    s_va = torch.from_numpy(sv[val_mask])

    def _export_weights() -> tuple[np.ndarray, ...]:
        if args.mlp_hidden > 0:
            return (
                adapter.fc1.weight.detach().numpy().copy(),
                adapter.fc1.bias.detach().numpy().copy(),
                adapter.fc2.weight.detach().numpy().copy(),
                adapter.fc2.bias.detach().numpy().copy(),
            )
        return (adapter.proj.weight.detach().numpy().copy(), adapter.proj.bias.detach().numpy().copy())

    best = (r1_b, pos_b, None)
    bs = min(128, len(title_groups))
    for step in range(1, args.steps + 1):
        idx = torch.from_numpy(_sample_unique_title_batch(title_groups, bs, rng))
        zp = adapter(p_tr[idx])
        zs = adapter(s_tr[idx])
        logits = (zp @ zs.T) / args.temp
        labels = torch.arange(len(idx))
        if hard_idx is not None:
            hn_vecs = gallery_t[torch.from_numpy(hard_idx[idx.numpy()])]  # (B, M, D)
            zh = adapter(hn_vecs.view(-1, pv.shape[1])).view(len(idx), args.hard_negs, -1)
            hard_logits = (zp[:, None, :] * zh).sum(dim=-1) / args.temp
            loss_p2s = F.cross_entropy(torch.cat([logits, hard_logits], dim=1), labels)
            loss = 0.5 * (loss_p2s + F.cross_entropy(logits.T, labels))
        else:
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                r1, r5, pos = _recall_at_k(adapter(p_va).numpy(), adapter(s_va).numpy(), va_titles)
            print(f"step {step:4d} | loss={loss.item():.4f} val R@1={r1:.3f} R@5={r5:.3f} pos_cos={pos:.3f}", flush=True)
            if (r1, pos) > (best[0], best[1]):
                best = (r1, pos, _export_weights())

    if best[2] is None:
        print("Adapter did not beat baseline on held-out cards; keeping original art.onnx")
        return
    append_adapter_to_onnx(args.src, args.out, best[2])
    print(f"Exported adapted art model to {args.out} (val R@1 {r1_b:.3f} -> {best[0]:.3f})")


if __name__ == "__main__":
    main()
