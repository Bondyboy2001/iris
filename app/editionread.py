"""Tells a 1st Edition card from a photo of it, for sets printed in both 1st Edition and Unlimited.

Two stages:
1. Fast path (EditionModel, models/edition.onnx, ~1.5 ms on 2 CPU threads): a compact RGB CNN inspects the two
   left-side edition bands stacked together. Confident 1st Edition (>= hi_prob) or confident Unlimited (<= lo_prob)
   answers return immediately without waking up RapidOCR.
2. Fallback (first_edition via RapidOCR): only runs when EditionModel is absent or unsure, reading strips across both
   places ("1st Edition", "1ª Edición", "1a Edizione", "1ª Edição", "1. Auflage") while rejecting "Limited Edition".
"""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app import onnxrun
from app.cardcrop import card_or_area, strips
from app.ml import MODEL_DIR, THREADS

# On a straightened card (cardcrop's margin included), as fractions of its width and height: the left half of the
# number's band, then the passcode's line. The strips are the number's strips' size, so the OCR batches them alike.
LEFT, RIGHT = 0.05, 0.5
TOPS = (0.655, 0.675, 0.695, 0.715, 0.735, 0.905, 0.92, 0.935, 0.95)
HEIGHT = 0.04
# "1st Edition", "1ª Edición", "1a Edizione", "1ª Edição", "1. Auflage", as OCR reads them, often missing a letter.
_FIRST = re.compile(r"1ST|EDITI|DITIO|DICI|DIDI|EDIZ|EDIÇ|ICION|AUFLAGE")
_LIMITED = re.compile(r"LIMI|ITED")
# Read so that only 1st Edition is read this way, never part of "Limited Edition": a strip reading one of these is enough
# on its own, so the rest needn't be read. A plain "EDITION" waits for every strip, as another may say Limited.
_SURELY_FIRST = re.compile(r"1ST|DICI|DIDI|EDIZ|EDIÇ|AUFLAGE")
# The strips under the artwork (older cards) are read first, as they say it surely more often; then the passcode's line.
FIRST_READ = 5

MODEL_FILE = "edition.onnx"
META_FILE = "edition.json"
H_HALF, W = 48, 192
UPPER_BOX = (0.04, 0.64, 0.52, 0.78)
LOWER_BOX = (0.04, 0.885, 0.54, 0.985)
DEFAULT_HI = 0.85
DEFAULT_LO = 0.15


def edition_crop_array(card: Image.Image) -> np.ndarray:
    """Stacks the two left-side edition bands as (3, 96, 192) float32 RGB in 0–255, matching train_edition.py."""
    rgb = card if card.mode == "RGB" else card.convert("RGB")
    w, h = rgb.size
    out = np.empty((H_HALF * 2, W, 3), dtype=np.float32)
    for i, (l, t, r, b) in enumerate((UPPER_BOX, LOWER_BOX)):
        crop = rgb.crop((round(l * w), round(t * h), round(r * w), round(b * h)))
        out[i * H_HALF:(i + 1) * H_HALF] = np.asarray(crop.resize((W, H_HALF), Image.Resampling.LANCZOS), dtype=np.float32)
    return out.transpose(2, 0, 1)


class EditionModel:
    """Fast ~1.5 ms ONNX binary classifier for 1st Edition vs Unlimited/Limited Edition."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self._session = onnxrun.session(model_dir / MODEL_FILE, THREADS)
        self._lock = threading.Lock()
        meta = onnxrun.thresholds(model_dir / META_FILE, hi_prob=DEFAULT_HI, lo_prob=DEFAULT_LO, temp=1.0)
        self.hi_prob, self.lo_prob = meta["hi_prob"], meta["lo_prob"]
        # Temperature calibration, as the server applies it (rust/iris-server/src/vision.rs).
        self.temp = max(meta["temp"], 0.05)

    def classify(self, card: Image.Image) -> tuple[bool | None, float]:
        """Returns (True, prob) if sure 1st Edition, (False, prob) if sure not 1st Edition, or (None, prob) if unsure."""
        x = np.ascontiguousarray(edition_crop_array(card)[None], dtype=np.float32)
        with self._lock:
            logit = float(self._session.run(None, {"bands": x})[0][0]) / self.temp
        p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        if p >= self.hi_prob:
            return True, p
        if p <= self.lo_prob:
            return False, p
        return None, p


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / MODEL_FILE).exists()


def _tidy(reads: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return [(re.sub(r"\s+", "", text.upper()), score) for text, score in reads]


def _best(reads: list[tuple[str, float]], pattern: re.Pattern) -> float | None:
    """The surest read saying 1st Edition by pattern, or None when none does or any says Limited Edition."""
    if any(_LIMITED.search(text) for text, _ in reads):
        return None
    return max((score for text, score in reads if pattern.search(text)), default=None)


def edition(img: Image.Image, ocr, found: tuple, model: EditionModel | None = None) -> tuple[bool, float | None]:
    """Whether the card says 1st Edition, and how likely it is to (None when nothing tells). The model (~1.5 ms) gives
    the odds outright; where it's unsure or can't see a card, the OCR decides, and when the OCR finds no mark the
    model's odds are kept under even, so they agree with the Unlimited picked."""
    verdict, odds = model.classify(found[0]) if model is not None and found[0] is not None else (None, None)
    if verdict is not None:
        return verdict, odds
    if (score := first_edition(img, ocr, found)) is not None:
        return True, score
    return False, min(odds, 0.5) if odds is not None else None


def first_edition(img: Image.Image, ocr, found: tuple | None = None) -> float | None:
    """How sure the OCR is that the card says 1st Edition (0 to 1), or None when it does not."""
    card, _, rough = found or card_or_area(img)
    target = card if card is not None else rough
    if target is None:
        return None
    bands = strips(np.asarray(target.convert("RGB")), TOPS, HEIGHT, LEFT, RIGHT)
    reads = _tidy(ocr.read_lines(bands[:FIRST_READ]))
    if (score := _best(reads, _SURELY_FIRST)) is not None:
        return score
    return _best(reads + _tidy(ocr.read_lines(bands[FIRST_READ:])), _FIRST)
