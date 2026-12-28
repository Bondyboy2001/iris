"""The number reader: a compact RGB CRNN with Squeeze-and-Excitation and multi-head vertical attention.

- RGB input preserves contrast between neutral-white sleeve glare and coloured card frames, as well as white ink on
  dark Xyz/Link frames.
- Depthwise-separable SE blocks turn the 96×224 RGB band into a 6×56 feature grid (height /16, width /4): ~5 columns
  per character for CTC while running ~2× faster on the NAS's CPU than a width /2 grid.
- Multi-head learned vertical attention collapses the 6 rows per column wherever the number sits in the band.
- A two-layer bidirectional LSTM models local character spacing and transitions, followed by a CTC head over the 37
  valid card-number characters plus blank.
"""

import math
import torch
from torch import nn

from data import ALPHABET, H, W


class _TransformerSeq(nn.Module):
    """Lightweight parallel 1D Transformer sequence encoder (alternative to BiLSTM; faster in WASM/CPU)."""

    def __init__(self, width: int = 192, out_dim: int = 288, layers: int = 2, heads: int = 4, max_len: int = 64):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, max_len, width) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        return self.proj(self.encoder(x + self.pos[:, :t]))


class SGMHead(nn.Module):
    """SVTRv2-inspired Semantic Guidance Module (TRAINING-ONLY, zero inference overhead).

    Guides the visual+sequence encoder during training by predicting each character from its left and right
    character context attending over the visual sequence. Discarded completely before ONNX export.
    """

    def __init__(self, feat_dim: int, vocab_size: int = len(ALPHABET) + 1, max_len: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos = vocab_size
        self.eos = vocab_size + 1
        self.pad = vocab_size + 2
        self.tok_emb = nn.Embedding(vocab_size + 3, feat_dim, padding_idx=self.pad)
        self.pos_emb = nn.Embedding(max_len, feat_dim)
        self.attn_l = nn.MultiheadAttention(feat_dim, num_heads=4, dropout=0.1, batch_first=True)
        self.attn_r = nn.MultiheadAttention(feat_dim, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(feat_dim)
        self.fc = nn.Linear(feat_dim, vocab_size + 2)

    def loss(self, seq_feats: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """seq_feats: (B, T, D), targets: (B, L) 1-indexed char IDs, lengths: (B,)."""
        b, l = targets.shape
        dev = seq_feats.device
        pos = torch.arange(l, device=dev)[None, :].clamp_max(self.pos_emb.num_embeddings - 1)
        # Build left-shifted (BOS, y0, y1, ...) and right-shifted (y1, ..., EOS) context embeddings
        left_tok = torch.full((b, l), self.bos, dtype=torch.long, device=dev)
        if l > 1:
            left_tok[:, 1:] = targets[:, :-1]
        right_tok = torch.full((b, l), self.eos, dtype=torch.long, device=dev)
        if l > 1:
            right_tok[:, :-1] = targets[:, 1:]
        for i in range(b):
            li = int(lengths[i].item())
            if li > 0 and li - 1 < l:
                right_tok[i, li - 1] = self.eos
            if li < l:
                left_tok[i, li:] = self.pad
                right_tok[i, li:] = self.pad

        ql = self.tok_emb(left_tok) + self.pos_emb(pos)
        qr = self.tok_emb(right_tok) + self.pos_emb(pos)
        cl, _ = self.attn_l(ql, seq_feats, seq_feats)
        cr, _ = self.attn_r(qr, seq_feats, seq_feats)
        logits_l = self.fc(self.norm(ql + cl))
        logits_r = self.fc(self.norm(qr + cr))
        mask = torch.arange(l, device=dev)[None, :] < lengths[:, None]
        if not mask.any():
            return seq_feats.sum() * 0.0
        tgt = targets[mask]
        return 0.5 * (
            nn.functional.cross_entropy(logits_l[mask], tgt, label_smoothing=0.05)
            + nn.functional.cross_entropy(logits_r[mask], tgt, label_smoothing=0.05)
        )


class SEBlock(nn.Module):
    """Depthwise-separable conv with Squeeze-and-Excitation and residual shortcut when shape matches."""

    def __init__(self, cin: int, cout: int, stride=(1, 1), k: int = 3):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(cin, cin, k, stride, k // 2, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.Hardswish(),
        )
        mid = max(16, cin // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cin, mid, 1),
            nn.Hardswish(),
            nn.Conv2d(mid, cin, 1),
            nn.Hardsigmoid(),
        )
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = cin == cout and tuple(stride) == (1, 1)
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = self.pw(y * self.se(y))
        return self.act(x + y if self.shortcut else y)


class NumberReader(nn.Module):
    def __init__(self, width: int = 192, hidden: int = 144, heads: int = 4, seq_type: str = "lstm"):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.seq_type = seq_type
        self.convs = nn.Sequential(
            nn.Conv2d(3, 32, 3, (2, 2), 1, bias=False), nn.BatchNorm2d(32), nn.Hardswish(),  # 48×112
            SEBlock(32, 64, (2, 2)), SEBlock(64, 64),                                         # 24×56
            SEBlock(64, 128, (2, 1), k=5), SEBlock(128, 128, k=5),                            # 12×56
            SEBlock(128, width, (2, 1), k=5), SEBlock(width, width, k=5), SEBlock(width, width, k=5),  # 6×56
        )
        self.score = nn.Conv2d(width, heads, 1)
        if seq_type == "transformer":
            self.rnn = _TransformerSeq(width, 2 * hidden)
        else:
            self.rnn = nn.LSTM(width, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15)
        self.head = nn.Linear(2 * hidden, len(ALPHABET) + 1)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 56, 2*hidden) sequence features (shared by CTC head and training-only SGM)."""
        x = x / 255.0
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True)
        f = self.convs((x - mean) / (std + 0.02))  # (B, C, 6, 56)
        b, c, r, t = f.shape
        w = torch.softmax(self.score(f), dim=2)    # (B, heads, 6, 56)
        fh = f.view(b, self.heads, c // self.heads, r, t)
        pooled = (fh * w[:, :, None]).sum(dim=3).reshape(b, c, t).transpose(1, 2)
        if self.seq_type == "transformer":
            return self.rnn(pooled)
        seq, _ = self.rnn(pooled)
        return seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 3, H, W) RGB 0–255. Returns log-probabilities (batch, columns=56, classes=38)."""
        return torch.log_softmax(self.head(self.encode_sequence(x)), dim=-1)


if __name__ == "__main__":
    model = NumberReader()
    print(sum(p.numel() for p in model.parameters()), "weights")
    print(model(torch.zeros(2, 3, H, W)).shape)
