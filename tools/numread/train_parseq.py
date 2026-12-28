"""PARSeq-Tiny (Permutation Language Modeling Transformer) card number reader.

Replaces CTC conditional-independence assumptions with bidirectional autoregressive/iterative Transformer
attention over 8x8 RGB visual patches from the 96x224 number band (`tools/numread/data.py`), dramatically
improving glare-occluded characters and foil ink on dark Xyz/Link frames.

    python tools/numread/train_parseq.py ~/iris-train/numread --steps 12000 --quantize
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_aug
from data import ALPHABET, H, W, band_in_region

PAD_ID = 0
BOS_ID = len(ALPHABET) + 1
EOS_ID = len(ALPHABET) + 2
VOCAB_SIZE = len(ALPHABET) + 3
MAX_LEN = 14


def encode_parseq(text: str) -> list[int]:
    ids = [BOS_ID] + [ALPHABET.index(c) + 1 for c in text if c in ALPHABET][: MAX_LEN - 2] + [EOS_ID]
    return ids + [PAD_ID] * (MAX_LEN - len(ids))


def decode_parseq(ids: np.ndarray) -> str:
    out = []
    for idx in ids.tolist():
        if idx == EOS_ID:
            break
        if 1 <= idx <= len(ALPHABET):
            out.append(ALPHABET[idx - 1])
    return "".join(out)


class PARSeqEncoder(nn.Module):
    """Lightweight ViT patch encoder over (B, 3, 96, 224) with 8x8 patches -> 12x28=336 visual tokens."""

    def __init__(self, dim: int = 192, depth: int = 4, heads: int = 6):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=8, stride=8)
        n_tok = (H // 8) * (W // 8)
        self.pos = nn.Parameter(torch.randn(1, n_tok, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 3, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch(x / 255.0 - 0.5).flatten(2).transpose(1, 2) + self.pos
        return self.norm(self.blocks(tok))


class PARSeqTiny(nn.Module):
    """Permutation Language Modeling decoder with 2-pass iterative refinement for ONNX inference."""

    def __init__(self, dim: int = 192, depth: int = 4, heads: int = 6, max_len: int = MAX_LEN):
        super().__init__()
        self.max_len = max_len
        self.encoder = PARSeqEncoder(dim=dim, depth=depth, heads=heads)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, dim)
        self.pos_queries = nn.Parameter(torch.randn(1, max_len - 1, dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 3, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.head = nn.Linear(dim, VOCAB_SIZE)

    def decode_step(
        self,
        mem: torch.Tensor,
        tgt_in: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        l = tgt_in.shape[1]
        q = self.pos_queries[:, :l] + self.tok_emb(tgt_in)
        h = self.decoder(q, mem, tgt_mask=tgt_mask)
        return self.head(h)

    def forward_train(self, images: torch.Tensor, tgt_tokens: torch.Tensor, perm_num: int = 4) -> torch.Tensor:
        """Trains with Permutation Language Modeling masks (L2R, R2L, and random permutations)."""
        mem = self.encoder(images)
        tgt_in = tgt_tokens[:, :-1]
        tgt_out = tgt_tokens[:, 1:]
        l = tgt_in.shape[1]
        dev = images.device

        perms = [torch.arange(l, device=dev), torch.arange(l - 1, -1, -1, device=dev)]
        for _ in range(max(0, perm_num - 2)):
            perms.append(torch.randperm(l, device=dev))

        losses = []
        for perm in perms:
            mask = torch.full((l, l), float("-inf"), device=dev)
            # Token at perm[j] can attend to earlier tokens perm[0..j] in this permutation.
            order = torch.argsort(perm)
            for i in range(l):
                for j in range(l):
                    if order[j] <= order[i]:
                        mask[i, j] = 0.0
            logits = self.decode_step(mem, tgt_in, tgt_mask=mask)
            losses.append(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1), ignore_index=PAD_ID, label_smoothing=0.05))
        return torch.stack(losses).mean()

    def forward(self, bands: torch.Tensor) -> torch.Tensor:
        """ONNX inference graph: greedy autoregressive pass + 1 iterative cloze refinement pass -> (B, L-1, V)."""
        b = bands.shape[0]
        l = self.max_len - 1
        dev = bands.device
        mem = self.encoder(bands)

        # Pass 1: causal left-to-right decoding
        causal = torch.triu(torch.full((l, l), float("-inf"), device=dev), diagonal=1)
        tokens = torch.full((b, l), BOS_ID, dtype=torch.long, device=dev)
        for step in range(l):
            logits = self.decode_step(mem, tokens, tgt_mask=causal)
            if step + 1 < l:
                tokens[:, step + 1] = logits[:, step].argmax(dim=-1)
        first_pred = logits.argmax(dim=-1)

        # Pass 2: bidirectional cloze refinement (each position sees all other predicted chars except itself)
        refine_in = torch.cat([torch.full((b, 1), BOS_ID, dtype=torch.long, device=dev), first_pred[:, :-1]], dim=1)
        diag_mask = torch.zeros((l, l), device=dev)
        diag_mask.fill_diagonal_(float("-inf"))
        refined_logits = self.decode_step(mem, refine_in, tgt_mask=diag_mask)
        return F.log_softmax(refined_logits, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path, help="numread cache dir (scan_regions.npy + scans.json + photo_regions.npy)")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out", type=Path, default=Path("models/numread-parseq.onnx"))
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    cache = args.cache.expanduser()
    scans = json.loads((cache / "scans.json").read_text())
    scan_reg = np.load(cache / "scan_regions.npy", mmap_mode="r")
    scan_tgt = np.array([encode_parseq(s["number"]) for s in scans], dtype=np.int64)

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    scan_reg_t = torch.from_numpy(np.array(scan_reg, dtype=np.uint8)).to(dev)
    scan_tgt_t = torch.from_numpy(scan_tgt).to(dev)

    model = PARSeqTiny().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rng = np.random.default_rng(0)

    base_quad = torch.from_numpy(band_in_region()).to(dev)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.from_numpy(rng.integers(0, len(scans), size=args.batch)).to(dev)
        reg = scan_reg_t[idx]
        strength = min(1.0, step / max(1, int(args.steps * 0.35)))
        images = gpu_aug.warp_regions(reg, base_quad, strength=strength, out_hw=(H, W))
        images = gpu_aug.photometric(images, strength=strength)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = model.forward_train(images, scan_tgt_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == args.steps:
            print(f"step {step:5d}/{args.steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out.with_suffix(".pt"))
    model.cpu().eval()
    fp32_path = args.out.with_name(f"{args.out.stem}-fp32.onnx") if args.quantize else args.out
    torch.onnx.export(
        model, torch.zeros(1, 3, H, W), str(fp32_path),
        input_names=["bands"], output_names=["log_probs"],
        dynamic_axes={"bands": {0: "n"}, "log_probs": {0: "n"}},
        opset_version=17, dynamo=False,
    )
    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32_path), str(args.out), weight_type=QuantType.QUInt8)
    print(f"Exported PARSeq-Tiny ONNX to {args.out}")


if __name__ == "__main__":
    main()
