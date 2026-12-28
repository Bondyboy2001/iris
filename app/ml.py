"""Shared ML constants, model file hashing, and ImageNet crop preprocessing."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THREADS = 2
SIDE = 224

# On a straightened card (cardcrop's margin included), as fractions of width and height: (left, top, right, bottom).
# Name foil, artwork holo, whole card, and level stars + attribute foil.
REGIONS = (
    (0.06, 0.04, 0.82, 0.115),
    (0.12, 0.18, 0.88, 0.71),
    (0.0, 0.0, 1.0, 1.0),
    (0.06, 0.11, 0.94, 0.20),
)

RARITY_BACKBONE = "rarity.onnx"
RARITY_FEATURE_VERSION = b"v3-4crop-ms-foil"


@functools.cache
def _hash_files(salt: bytes, parts: tuple[tuple[Path, int, int], ...]) -> str:
    h = hashlib.sha256(salt)
    for path, _, _ in parts:
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def file_hash(paths: Iterable[Path], salt: bytes = b"") -> str:
    """Short cached SHA-256 over salt and the contents of existing paths (keyed by size + mtime_ns)."""
    parts: list[tuple[Path, int, int]] = []
    for path in paths:
        if path.exists():
            stat = path.stat()
            parts.append((path, stat.st_size, stat.st_mtime_ns))
    return _hash_files(salt, tuple(parts))


def rarity_backbone_id(model_dir: Path = MODEL_DIR) -> str:
    """Short hash of the rarity feature pipeline (rarity.onnx, cardcrop.onnx when present, and feature layout)."""
    return file_hash((model_dir / RARITY_BACKBONE, model_dir / "cardcrop.onnx"), salt=RARITY_FEATURE_VERSION)


def crops(card: Image.Image, regions: tuple = REGIONS) -> np.ndarray:
    """The card's regions, each resized to SIDE square and ImageNet-normalised: (n, 3, SIDE, SIDE)."""
    if card.mode != "RGB":
        card = card.convert("RGB")
    w, h = card.size
    out = np.empty((len(regions), 3, SIDE, SIDE), dtype=np.float32)
    for i, (left, top, right, bottom) in enumerate(regions):
        box = (round(left * w), round(top * h), round(right * w), round(bottom * h))
        region = card if box == (0, 0, w, h) else card.crop(box)
        pixels = np.asarray(region.resize((SIDE, SIDE), Image.Resampling.BICUBIC))
        out[i] = pixels.transpose(2, 0, 1)
    out /= 255
    out -= MEAN[:, None, None]
    out /= STD[:, None, None]
    return out
