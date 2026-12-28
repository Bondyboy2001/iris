"""Adds every card artindex.npz is missing, fetched from YGOProDeck, to the index in place, keeping its embedder tag.

build_artindex.py makes a fresh index and re-exports art.onnx (a new tag, so the shipped INT8 model would have to be
swapped too). This only appends prototypes embedded by the same frozen torch model the index was built from, so the
shipped art.onnx and its tag stay as they are.

    uv run --with torch --with timm python tools/extend_artindex.py ~/iris-train --index models/artindex.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_artindex import ARCH, _embed_ygoprodeck, cluster_card_vectors
from app.rarityread import SIDE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="training data dir with iris.db (for the catalog's card titles)")
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--arch", default=ARCH)
    args = ap.parse_args()

    z = np.load(args.index, allow_pickle=False)
    titles = [str(t) for t in z["titles"].tolist()]
    vecs = z["vectors"]
    embedder = str(z["embedder"])
    print(f"{args.index}: {len(titles)} prototypes, {len(set(titles))} cards, {embedder}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.arch, pretrained=True, num_classes=0, img_size=SIDE).eval().to(dev)
    new = _embed_ygoprodeck(set(titles), args.data.expanduser() / "iris.db", dev, model)

    add_t, add_v = [], []
    for title in sorted(new):
        for proto in cluster_card_vectors(new[title]):
            add_t.append(title)
            add_v.append(proto.astype(np.float16))
    out = args.out or args.index
    np.savez_compressed(out, vectors=np.concatenate([vecs, np.stack(add_v)]) if add_v else vecs,
                        titles=np.array(titles + add_t), embedder=np.array(embedder),
                        appended_from=np.array(f"torch:{args.arch}"))
    print(f"Wrote {out}: +{len(add_t)} prototypes, {len(set(titles) | set(add_t))} cards", flush=True)


if __name__ == "__main__":
    main()
