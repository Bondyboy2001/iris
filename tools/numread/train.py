"""Trains the RGB number reader (model.py) on CUDA/MPS and scores it on the binder's photos.

Optimised for NVIDIA Blackwell (RTX 5080):
- Regions live directly in CUDA VRAM (uint8), augmented sync-free on GPU with BF16 DCT + compiled photometric ops.
- Conv encoder runs in channels_last (NHWC) with BF16 autocast, TF32, fused AdamW, and fused _foreach_lerp_ EMA.
- Zero CPU-GPU synchronisations between report intervals.

    python tools/numread/train.py ~/iris-train/numread --synthetic --real none
    python tools/numread/train.py ~/iris-train/numread --synthetic --folds
    python tools/numread/train.py ~/iris-train/numread --synthetic --real all
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode
import gpu_aug
from baseline import known
from data import band, encode
from model import NumberReader, SGMHead

FOLDS = 5


def fold_of(card: str) -> int:
    return int(hashlib.md5(card.encode()).hexdigest(), 16) % FOLDS


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FastEMA:
    """Exponential moving average using fused _foreach_lerp_ (one CUDA kernel instead of a Python loop)."""

    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self._ema_params = list(self.module.parameters())
        self._src_params = list(model.parameters())
        self._ema_bufs = list(self.module.buffers())
        self._src_bufs = list(model.buffers())

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self._ema_params, self._src_params, 1.0 - self.decay)
        for eb, sb in zip(self._ema_bufs, self._src_bufs):
            eb.copy_(sb)

    def prepare_eval(self) -> nn.Module:
        if hasattr(self.module, "rnn") and hasattr(self.module.rnn, "flatten_parameters"):
            self.module.rnn.flatten_parameters()
        return self.module


class Source:
    """Regions and their encoded labels. Kept in VRAM on CUDA (fast) and CPU uint8 on MPS/CPU."""

    def __init__(self, regions: np.ndarray, labels: list[str], dev: torch.device, in_vram: bool = True):
        self.dev = dev
        self.on_gpu = dev.type == "cuda" and in_vram
        if self.on_gpu:
            arr = np.array(regions, copy=True) if not regions.flags.writeable else np.ascontiguousarray(regions)
            self.regions = torch.from_numpy(arr).to(dev)
        else:
            self.regions = regions
        encoded = [encode(x) for x in labels]
        self.targets = torch.zeros(len(labels), max(map(len, encoded)), dtype=torch.long)
        for i, e in enumerate(encoded):
            self.targets[i, :len(e)] = torch.tensor(e)
        if self.on_gpu:
            self.targets = self.targets.to(dev)
        self.lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long, device=dev if self.on_gpu else "cpu")

    def __len__(self):
        return len(self.lengths)

    def draw(self, n: int, strength: float, compile_photo: bool):
        if self.on_gpu:
            idx = torch.randint(0, len(self), (n,), device=self.dev)
            return gpu_aug.augment(self.regions[idx], strength, compile_photo), self.targets[idx], self.lengths[idx]
        idx = np.random.randint(0, len(self), size=n)
        batch_regions = torch.from_numpy(np.ascontiguousarray(self.regions[idx])).to(self.dev, non_blocking=True)
        return gpu_aug.augment(batch_regions, strength, False), self.targets[idx], self.lengths[idx]


def draw_batch(sources: list[tuple[Source, float]], size: int, strength: float, compile_photo: bool):
    parts = [s.draw(max(1, round(size * share)), strength, compile_photo) for s, share in sources if share > 0]
    width = max(p[1].shape[1] for p in parts)
    targets = torch.cat([nn.functional.pad(p[1], (0, width - p[1].shape[1])) for p in parts])
    return torch.cat([p[0] for p in parts]), targets, torch.cat([p[2] for p in parts])


@torch.no_grad()
def log_probs_of(model: nn.Module, bands: torch.Tensor, size: int = 256) -> torch.Tensor:
    model.eval()
    dev = next(model.parameters()).device
    return torch.cat([model(bands[i:i + size].to(dev)).float().cpu() for i in range(0, len(bands), size)])


def score_photos(model, photos: list[dict], rows: list[int], bands, index, owned) -> dict[str, dict]:
    upright, turned = (log_probs_of(model, b[rows]) for b in bands)
    out = {}
    for k, r in enumerate(rows):
        reads = [decode.read(upright[k], index, owned), decode.read(turned[k], index, owned)]
        number, sure, gap = max(reads, key=lambda x: (x[0] is not None, x[1]))
        out[photos[r]["photo"]] = {"number": number, "sure": sure, "gap": gap, "want": photos[r]["number"]}
    return out


def tally(reads: dict[str, dict], sure: float = -1e9, gap: float = 0.0) -> dict[str, int]:
    t = {"right": 0, "wrong": 0, "unread": 0}
    for r in reads.values():
        kept = r["number"] is not None and r["sure"] >= sure and r["gap"] >= gap
        t["unread" if not kept else "right" if r["number"] == r["want"] else "wrong"] += 1
    return t


def _build_sources(args, cache: Path, dev: torch.device, photos: list[dict], train_photos: list[int]):
    scans = np.load(cache / "scan_regions.npy", mmap_mode="r")
    labels = json.loads((cache / "scan_labels.json").read_text())
    keep = list(range(len(labels)))
    if (cache / "scan_ok.json").exists() and not args.all_scans:
        ok = json.loads((cache / "scan_ok.json").read_text())
        if len(ok) == len(labels):
            keep = [i for i in keep if ok[i]]
    sources = [(Source(np.asarray(scans[keep]), [labels[i] for i in keep], dev, args.vram), 1.0)]
    described = [f"{len(keep)} scans"]
    if train_photos:
        photo_regions = np.load(cache / "photo_regions.npy", mmap_mode="r")
        sources.append((Source(np.asarray(photo_regions[train_photos]), [photos[i]["label"] for i in train_photos], dev, args.vram),
                        args.photo_share))
        described.append(f"{len(train_photos)} photos")
    if args.synthetic and (cache / "synth_regions.npy").exists():
        synth_labels = json.loads((cache / "synth_labels.json").read_text())
        sources.append((Source(np.load(cache / "synth_regions.npy", mmap_mode="r"), synth_labels, dev, args.vram), args.synth_share))
        described.append(f"{len(synth_labels)} synthetic")
    if args.ebay and (cache / "ebay_regions.npy").exists():
        ebay_labels = json.loads((cache / "ebay_labels.json").read_text())
        sources.append((Source(np.load(cache / "ebay_regions.npy", mmap_mode="r"), ebay_labels, dev, args.vram), args.ebay_share))
        described.append(f"{len(ebay_labels)} ebay")
    total = sum(share for _, share in sources)
    return [(s, share / total) for s, share in sources], described


def train(args, dev, cache: Path, train_photos: list[int], test_rows: list[int], name: str) -> dict:
    photos = json.loads((cache / "photos.json").read_text())
    sources, described = _build_sources(args, cache, dev, photos, train_photos)
    print(f"{name}: {', '.join(described)}; scoring {len(test_rows)} photos on {dev}", flush=True)

    is_cuda = dev.type == "cuda"
    bands = [torch.from_numpy(np.stack([band(np.asarray(r)) for r in np.load(cache / f, mmap_mode="r")])
                              .transpose(0, 3, 1, 2)).float().to(dev if args.vram else "cpu")
             for f in ("photo_regions.npy", "photo_regions_turned.npy")]
    index, owned = known(args.data.expanduser() if args.data else cache.parent)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = NumberReader(seq_type=args.seq).to(dev)
    if args.init:
        state = torch.load(args.init.expanduser(), map_location=dev, weights_only=True)
        model.load_state_dict(state)
    if args.freeze_rnn:
        for p in (*model.rnn.parameters(), *model.head.parameters()):
            p.requires_grad_(False)
    if is_cuda and hasattr(model.rnn, "flatten_parameters"):
        model.rnn.flatten_parameters()
    sgm = SGMHead(model.head.in_features).to(dev) if args.sgm_weight > 0 and not args.freeze_rnn else None
    ema = FastEMA(model, args.ema)
    run = torch.compile(model) if (args.compile and is_cuda and sgm is None) else model
    params = [p for p in model.parameters() if p.requires_grad]
    if sgm is not None:
        params += list(sgm.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.02, fused=is_cuda)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.08)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    start = time.time()
    running = torch.zeros((), device=dev)
    n_acc = 0
    for step in range(1, args.steps + 1):
        strength = min(1.0, 0.2 + 0.8 * step / (args.ramp * args.steps))
        images, targets, lengths = draw_batch(sources, args.batch, strength, compile_photo=args.compile)
        model.train()
        if sgm is not None:
            sgm.train()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=is_cuda):
            if sgm is not None:
                seq = model.encode_sequence(images)
                lp = torch.log_softmax(model.head(seq), dim=-1)
            else:
                seq = None
                lp = run(images)
        lp = lp.float().transpose(0, 1)
        if dev.type == "mps":
            lp = lp.cpu()
        else:
            targets, lengths = targets.to(dev), lengths.to(dev)
        in_len = torch.full((lp.shape[1],), lp.shape[0], dtype=torch.long, device=lp.device)
        loss = ctc(lp, targets, in_len, lengths)
        if sgm is not None and seq is not None:
            loss = loss + args.sgm_weight * sgm.loss(seq.float(), targets.to(dev), lengths.to(dev))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        ema.update()

        running += loss.detach()
        n_acc += 1
        if step % args.report == 0 or step == args.steps:
            avg_loss = float(running.item()) / max(1, n_acc)
            running.zero_()
            n_acc = 0
            elapsed = time.time() - start
            rate = step * args.batch / max(elapsed, 1e-6)
            line = f"  step {step}: loss {avg_loss:.3f}, damage {strength:.2f}, {elapsed:.0f}s ({rate:.0f} imgs/s)"
            if test_rows:
                t = tally(score_photos(ema.prepare_eval(), photos, test_rows, bands, index, owned))
                line += f" | {t['right']} right, {t['wrong']} wrong, {t['unread']} unread of {len(test_rows)}"
            print(line, flush=True)
    torch.save(ema.prepare_eval().state_dict(), cache / f"{name}.pt")
    return score_photos(ema.prepare_eval(), photos, test_rows, bands, index, owned) if test_rows else {}


def is_token(photo: dict) -> bool:
    return photo["card"].startswith("Token")


def boosted(rows: list[int], photos: list[dict], boost: int) -> list[int]:
    """Token photos repeated boost times, since a binder has few of them and their numbers are unusual."""
    return [i for i in rows for _ in range(boost if is_token(photos[i]) else 1)]


def summary(reads: dict[str, dict], baseline: dict[str, dict], photos: list[dict]) -> None:
    print("Reader alone, every read:", tally(reads))
    tokens = {p["photo"] for p in photos if is_token(p)}
    print(f"  tokens ({len(tokens)}):", tally({k: r for k, r in reads.items() if k in tokens}),
          "| other cards:", tally({k: r for k, r in reads.items() if k not in tokens}))
    wrong = [r for r in reads.values() if r["number"] is not None and r["number"] != r["want"]]
    cut_sure = max((r["sure"] for r in wrong), default=-1e9) + 1e-6
    cut_gap = max((r["gap"] for r in wrong), default=0.0) + 1e-6
    if wrong:
        print(f"Reader alone, surer than every wrong read ({cut_sure:.3f} a character):", tally(reads, sure=cut_sure),
              f"| or further ahead of the next number (by {cut_gap:.2f}):", tally(reads, gap=cut_gap))
    for label, kept in (("sureness", lambda r: r["sure"] >= cut_sure), ("lead", lambda r: r["gap"] >= cut_gap)):
        t = {"right": 0, "wrong": 0, "unread": 0, "left to rapidocr": 0}
        for photo, r in reads.items():
            number = r["number"] if r["number"] is not None and kept(r) else None
            if number is None:
                t["left to rapidocr"] += 1
                number = baseline.get(photo, {}).get("number")
            t["unread" if number is None else "right" if number == r["want"] else "wrong"] += 1
        print(f"Reader, then RapidOCR when it's unsure (by {label}):", t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--folds", action="store_true", help="train 5 models, scoring every photo with one that never saw it")
    ap.add_argument("--real", default="none", help="'none', 'all', or a fold number to hold out")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--ema", type=float, default=0.997)
    ap.add_argument("--ramp", type=float, default=0.35, help="share of training over which damage rises to full")
    ap.add_argument("--photo-share", type=float, default=0.25, help="photos' share of each batch, against scans' 1")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synth-share", type=float, default=1.0)
    ap.add_argument("--ebay", action="store_true", help="include real art-verified eBay photos (ebay_regions.npy)")
    ap.add_argument("--ebay-share", type=float, default=1.0)
    ap.add_argument("--all-scans", action="store_true", help="keep scans even if clean.py flagged them")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--report", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="numread")
    ap.add_argument("--token-boost", type=int, default=4, help="times each token photo is repeated in training")
    ap.add_argument("--init", type=Path, help="checkpoint .pt to initialise weights from for fine-tuning")
    ap.add_argument("--freeze-rnn", action="store_true", help="freeze BiLSTM + CTC head so only CNN/attention adapts")
    ap.add_argument("--seq", choices=("lstm", "transformer"), default="lstm",
                    help="sequence encoder: BiLSTM (default) or lightweight 1D Transformer (faster in WASM)")
    ap.add_argument("--sgm-weight", type=float, default=0.5,
                    help="SVTRv2-style training-only Semantic Guidance Module loss weight (0 ms inference overhead)")
    ap.add_argument("--host-regions", dest="vram", action="store_false",
                    help="keep training regions in host memory, not VRAM (for a GPU shared with other jobs)")
    ap.add_argument("--exclude", type=Path, help="file of photo names never to train on (a test set)")
    ap.add_argument("--data", type=Path, help="Iris data folder whose iris.db gives the known numbers (default: cache's parent)")
    args = ap.parse_args()
    cache, dev = args.cache.expanduser(), device()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    photos = json.loads((cache / "photos.json").read_text())
    base_path = cache / "baseline.json"
    baseline = json.loads(base_path.read_text()) if base_path.exists() else {}
    everyone = list(range(len(photos)))
    if args.exclude:
        left_out = set(args.exclude.read_text().split())
        everyone = [i for i in everyone if photos[i]["photo"] not in left_out]
        print(f"{len(photos) - len(everyone)} photos left out as the test set")
    reads: dict[str, dict] = {}
    if args.folds:
        for k in range(FOLDS):
            held = [i for i in everyone if fold_of(photos[i]["card"]) == k]
            reads |= train(args, dev, cache, boosted([i for i in everyone if i not in held], photos, args.token_boost),
                           held, f"{args.name}-fold{k}")
    elif args.real == "none":
        reads = train(args, dev, cache, [], everyone, args.name)
    elif args.real == "all":
        train(args, dev, cache, boosted(everyone, photos, args.token_boost), [], args.name)
    else:
        held = [i for i in everyone if fold_of(photos[i]["card"]) == int(args.real)]
        reads = train(args, dev, cache, boosted([i for i in everyone if i not in held], photos, args.token_boost), held,
                      args.name)
    if reads:
        (cache / f"{args.name}-reads.json").write_text(json.dumps(reads))
        summary(reads, baseline, photos)


if __name__ == "__main__":
    main()
