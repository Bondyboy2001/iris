"""Artwork embeddings from a dedicated frozen ONNX model (`models/art.onnx`, DINOv2-Small INT8).

Decoupled from the rarity backbone so `rarity.onnx` can specialise in foil/rarity texture while artwork
matching (`app/artmatch.py`'s ArtIndex) gets a stronger self-supervised embedding that holds up under
glare and sleeves.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from app import onnxrun
from app.ml import MODEL_DIR, REGIONS, THREADS, crops, file_hash, rarity_backbone_id

ART = "art.onnx"


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / ART).exists()


def embedder_id(model_dir: Path = MODEL_DIR) -> str:
    """Which embedder art features come from: the dedicated art model when present, else the rarity backbone."""
    path = model_dir / ART
    if path.exists():
        return "art:" + file_hash((path,))
    return "rarity:" + rarity_backbone_id(model_dir)


class ArtModel:
    """Frozen artwork embedder: runs a card's artwork crop through art.onnx and L2-normalises."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self._session = onnxrun.session(model_dir / ART, THREADS)

    def embed(self, normed: np.ndarray) -> np.ndarray:
        """(n, 3, SIDE, SIDE) ImageNet-normalised crops -> (n, d) L2-normalised embeddings."""
        raw = self._session.run(None, {"crops": normed})[0]
        return (raw / (np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    def features(self, card: Image.Image) -> np.ndarray:
        return self.embed(crops(card, REGIONS[1:2]))[0]
