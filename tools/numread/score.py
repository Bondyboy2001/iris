"""Scores trained readers (.pt checkpoints) alone on every cached binder photo, as train.py scores its held-out photos,
and writes each one's reads to <cache>/<name>-reads.json.

    python tools/numread/score.py ~/iris-train/numread-b2 --data ~/iris-train/live v9-ebay-ft-all v9-ebay
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import known
from data import band
from model import NumberReader
from train import device, score_photos, tally


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--data", type=Path, help="Iris data folder whose iris.db gives the known numbers")
    args = ap.parse_args()
    cache, dev = args.cache.expanduser(), device()
    photos = json.loads((cache / "photos.json").read_text())
    bands = [torch.from_numpy(np.stack([band(np.asarray(r)) for r in np.load(cache / f, mmap_mode="r")])
                              .transpose(0, 3, 1, 2)).float().to(dev)
             for f in ("photo_regions.npy", "photo_regions_turned.npy")]
    index, owned = known(args.data.expanduser() if args.data else cache.parent)
    for name in args.names:
        model = NumberReader().to(dev)
        model.load_state_dict(torch.load(cache / f"{name}.pt", map_location=dev, weights_only=True))
        reads = score_photos(model.eval(), photos, list(range(len(photos))), bands, index, owned)
        (cache / f"{name}-reads.json").write_text(json.dumps(reads))
        print(name, tally(reads), flush=True)


if __name__ == "__main__":
    main()
