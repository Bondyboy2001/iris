"""Tells a card's rarity from a photo of it, for picking the rarity of a card read off a photo.

Four crops (name, artwork, whole card, stars/attribute) are cut from the straightened card and run through a
multi-scale ConvNeXtV2 ONNX backbone (pooled stage-4 features plus mid-stage mean+std texture statistics),
L2-normalised per crop, and joined with a compact 29-d foil/texture/metallic descriptor; a linear layer trained
on the binder's own photos (tools/train_rarity.py / app/raritylearn.py) scores the rarities. Artwork matching is
decoupled: `art_features` comes from the dedicated art model (`models/art.onnx`) when it's shipped.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import artread, onnxrun
from app.ml import (
    MEAN,
    MODEL_DIR,
    RARITY_BACKBONE as BACKBONE,
    RARITY_FEATURE_VERSION as FEATURE_VERSION,
    REGIONS,
    SIDE,
    STD,
    THREADS,
    crops,
    rarity_backbone_id as backbone_id,
)

HEAD = "rarity.json"
FOIL_DIM = 29
FFT_FOIL_DIM = 12
_UNSET = object()


def foil_features(card: Image.Image) -> np.ndarray:
    """Compact L2-normalised 29-d foil/texture descriptor: gold/silver/black name ink, diagonal Secret Rare holo
    energy, Ghost Rare desaturation, embossed star texture, and metallic outer border."""
    rgb = card if card.mode == "RGB" else card.convert("RGB")
    w, h = rgb.size
    out: list[float] = []

    # 1. Name strip: gold (UR/UtR) vs silver/rainbow (R/ScR) vs black ink (C/SR)
    name = np.asarray(rgb.crop((round(0.06 * w), round(0.04 * h), round(0.82 * w), round(0.115 * h))).resize((160, 28)))
    nhsv = cv2.cvtColor(name, cv2.COLOR_RGB2HSV).astype(np.float32)
    nh, ns, nv = nhsv[..., 0], nhsv[..., 1], nhsv[..., 2]
    out.extend([
        float(((nh >= 14) & (nh <= 40) & (ns > 55) & (nv > 100)).mean()),
        float(((ns < 40) & (nv > 170)).mean()),
        float((nv < 65).mean()),
        float((nv > 210).mean()),
        float(ns.mean()) / 255.0, float(ns.std()) / 255.0,
        float(nv.mean()) / 255.0, float(nv.std()) / 255.0,
    ])

    # 2. Artwork: 45-deg diagonal holo ratio (ScR/PScR), embossing/Laplacian (UtR), low saturation (HGR Ghost Rare)
    art = np.asarray(rgb.crop((round(0.12 * w), round(0.18 * h), round(0.88 * w), round(0.71 * h))).resize((160, 160)))
    ag = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ahsv = cv2.cvtColor(art, cv2.COLOR_RGB2HSV).astype(np.float32)
    gx = cv2.Sobel(ag, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ag, cv2.CV_32F, 0, 1, ksize=3)
    gd1, gd2 = (gx + gy) * 0.7071, (gx - gy) * 0.7071
    lap = cv2.Laplacian(ag, cv2.CV_32F)
    ang, mag = np.arctan2(gy, gx), np.hypot(gx, gy)
    diag = (np.abs(np.abs(ang) - np.pi / 4) < 0.25) | (np.abs(np.abs(ang) - 3 * np.pi / 4) < 0.25)
    axis = (np.abs(ang) < 0.25) | (np.abs(np.abs(ang) - np.pi / 2) < 0.25) | (np.abs(np.abs(ang) - np.pi) < 0.25)
    diag_ratio = float(mag[diag].mean()) / (float(mag[axis].mean()) + 1e-4) if diag.any() and axis.any() else 1.0
    out.extend([
        diag_ratio,
        float(np.abs(gd1).mean()) / (float(np.abs(gd2).mean()) + 1e-4),
        float(np.abs(lap).mean()) / 255.0, float(lap.std()) / 255.0,
        float(np.percentile(mag, 90)) / 255.0, float(np.percentile(mag, 98)) / 255.0,
        float(ahsv[..., 1].mean()) / 255.0, float(ahsv[..., 1].std()) / 255.0,
        float(ahsv[..., 2].mean()) / 255.0, float(ahsv[..., 2].std()) / 255.0,
        float((ahsv[..., 1] < 35).mean()),
        float((ahsv[..., 2] > 235).mean()),
    ])

    # 3. Stars + attribute strip: UtR embossed foil vs UR/SR matte print
    stars = np.asarray(rgb.crop((round(0.08 * w), round(0.115 * h), round(0.92 * w), round(0.185 * h))).resize((160, 24)))
    sg = cv2.cvtColor(stars, cv2.COLOR_RGB2GRAY).astype(np.float32)
    shsv = cv2.cvtColor(stars, cv2.COLOR_RGB2HSV).astype(np.float32)
    slap = cv2.Laplacian(sg, cv2.CV_32F)
    out.extend([
        float(np.abs(slap).mean()) / 255.0, float(slap.std()) / 255.0,
        float(shsv[..., 1].mean()) / 255.0, float(shsv[..., 2].mean()) / 255.0,
        float((shsv[..., 2] > 220).mean()),
    ])

    # 4. Outer top border: Gold Rare / Gold Secret / QCSR foil borders
    border = np.asarray(rgb.crop((round(0.06 * w), round(0.02 * h), round(0.94 * w), round(0.055 * h))).resize((120, 16)))
    bhsv = cv2.cvtColor(border, cv2.COLOR_RGB2HSV).astype(np.float32)
    out.extend([
        float(((bhsv[..., 0] >= 14) & (bhsv[..., 0] <= 40) & (bhsv[..., 1] > 60)).mean()),
        float(bhsv[..., 1].mean()) / 255.0,
        float(bhsv[..., 2].mean()) / 255.0,
        float(bhsv[..., 2].std()) / 255.0,
    ])

    vec = np.array(out, dtype=np.float32)
    return vec / (float(np.linalg.norm(vec)) + 1e-8)


def fft_foil_features(card: Image.Image) -> np.ndarray:
    """12-d L2-normalised 2D-FFT directional holo diffraction descriptor on artwork & name strip.

    Separates Secret Rare (45°/135° diagonal lines), Prismatic/Starlight/QCSR (0°/90° crosshatch grids),
    and Ultimate/Collector's Rare (high-frequency embossed relief) even under diffuse sleeve glare.
    """
    rgb = card if card.mode == "RGB" else card.convert("RGB")
    w, h = rgb.size
    art = np.asarray(rgb.crop((round(0.12 * w), round(0.18 * h), round(0.88 * w), round(0.71 * h))).resize((128, 128)))
    ag = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ag -= ag.mean()
    win = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(ag * win)))
    cy, cx = 64, 64
    yy, xx = np.mgrid[-cy:cy, -cx:cx]
    rad = np.hypot(xx, yy)
    ang = np.arctan2(yy, xx)
    total = float(spec[rad >= 4].sum()) + 1e-6

    mid = (rad >= 8) & (rad < 28)
    high = (rad >= 28) & (rad < 58)
    diag = (np.abs(np.abs(ang) - np.pi / 4) < 0.22) | (np.abs(np.abs(ang) - 3 * np.pi / 4) < 0.22)
    d45 = np.abs(ang - np.pi / 4) < 0.22
    d135 = np.abs(ang + np.pi / 4) < 0.22
    axis = (np.abs(ang) < 0.22) | (np.abs(np.abs(ang) - np.pi / 2) < 0.22) | (np.abs(np.abs(ang) - np.pi) < 0.22)

    mid_diag = float(spec[mid & diag].mean())
    mid_axis = float(spec[mid & axis].mean())
    hi_diag = float(spec[high & diag].mean())
    hi_axis = float(spec[high & axis].mean())
    e_45 = float(spec[mid & d45].mean())
    e_135 = float(spec[mid & d135].mean())

    # Also inspect HSV saturation-channel FFT for rainbow holo periodicity (independent of ink brightness)
    asat = cv2.cvtColor(art, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    asat -= asat.mean()
    sspec = np.abs(np.fft.fftshift(np.fft.fft2(asat * win)))
    stotal = float(sspec[rad >= 4].sum()) + 1e-6

    out = [
        mid_diag / (mid_axis + 1e-4),
        hi_diag / (hi_axis + 1e-4),
        e_45 / (e_135 + 1e-4),
        float(spec[mid].sum()) / total,
        float(spec[high].sum()) / total,
        float(spec[high & diag].sum()) / total,
        float(spec[high & axis].sum()) / total,
        float(np.percentile(spec[mid], 99)) / (float(spec[mid].mean()) + 1e-4),
        float(np.percentile(spec[high], 99)) / (float(spec[high].mean()) + 1e-4),
        float(sspec[mid].sum()) / stotal,
        float(sspec[high].sum()) / stotal,
        float(sspec[mid & diag].mean()) / (float(sspec[mid & axis].mean()) + 1e-4),
    ]
    vec = np.array(out, dtype=np.float32)
    return vec / (float(np.linalg.norm(vec)) + 1e-8)


class RarityModel:
    def __init__(self, model_dir: Path = MODEL_DIR, learned: Path | None = None):
        """learned is a last layer taught from the binder's photos (raritylearn), used once it exists in place of the
        one shipped in model_dir, and read again whenever it changes. One taught on another backbone's features is
        ignored until it is taught again."""
        self._model_dir = model_dir
        self._session = onnxrun.session(model_dir / BACKBONE, THREADS)
        self.backbone = backbone_id(model_dir)
        self._shipped = model_dir / HEAD
        self._learned = learned
        self._art: object = _UNSET
        self._head: tuple[float | None, list[str], np.ndarray, np.ndarray] | None = None

    def _current_head(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        try:
            stamp = self._learned.stat().st_mtime if self._learned else None
        except OSError:
            stamp = None
        if self._head is None or self._head[0] != stamp:
            try:
                head = json.loads(self._learned.read_text()) if stamp is not None else None
            except (OSError, ValueError):
                head = None
            if not head or head.get("backbone") != self.backbone:
                head = json.loads(self._shipped.read_text())
            temp = max(0.05, float(head.get("temperature", 1.0)))
            w = np.array(head["weight"], np.float32) / temp
            b = np.array(head["bias"], np.float32) / temp
            self._head = (stamp, head["classes"], w, b)
        return self._head[1:]

    @property
    def classes(self) -> list[str]:
        return self._current_head()[0]

    def features(self, card: Image.Image) -> np.ndarray:
        """L2-normalised backbone features of the 4 card regions plus the 29-d foil/texture descriptor."""
        raw = self._session.run(None, {"crops": crops(card)})[0]
        normed = raw / (np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)
        return np.concatenate([normed.reshape(-1), foil_features(card)], axis=0).astype(np.float32, copy=False)

    def _art_model(self):
        """The dedicated artwork embedder (models/art.onnx) when shipped, else None (made once)."""
        if self._art is _UNSET:
            self._art = artread.ArtModel(self._model_dir) if artread.available(self._model_dir) else None
        return self._art

    def art_embedder(self) -> str:
        """The embedder art_features() produces — the string build_artindex stored in artindex.npz."""
        return artread.embedder_id(self._model_dir)

    def _crop_dim(self) -> int:
        """The backbone's per-crop embedding width (-1 when the ONNX shape can't say)."""
        try:
            dim = self._session.get_outputs()[0].shape[-1]
            return dim if isinstance(dim, int) else -1
        except (IndexError, TypeError, AttributeError):
            return -1

    def features_with_art(self, card: Image.Image, art_vec: np.ndarray) -> np.ndarray:
        """Like features(), reusing an artwork embedding (REGIONS[1]) already computed by art_features() — only
        when it came from this backbone; a dedicated art model's vector doesn't fit the artwork slot."""
        if art_vec.shape[0] != self._crop_dim():
            return self.features(card)
        raw = self._session.run(None, {"crops": crops(card, (REGIONS[0], REGIONS[2], REGIONS[3]))})[0]
        normed = raw / (np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-8)
        parts = np.concatenate([normed[0], art_vec, normed[1], normed[2]], axis=0)
        return np.concatenate([parts, foil_features(card)], axis=0).astype(np.float32, copy=False)

    def art_features(self, card: Image.Image) -> np.ndarray:
        """The artwork embedding ArtIndex matches in: the dedicated art model's when shipped, else
        art_vector(features(card)) at a quarter of the cost, with only the artwork's region through the backbone."""
        if (art := self._art_model()) is not None:
            return art.features(card)
        raw = self._session.run(None, {"crops": crops(card, REGIONS[1:2])})[0][0]
        return (raw / (np.linalg.norm(raw) + 1e-8)).astype(np.float32, copy=False)

    @staticmethod
    def art_vector(feats: np.ndarray) -> np.ndarray:
        """Extracts the artwork crop's embedding (REGIONS[1]) from a features() vector."""
        dim = (len(feats) - FOIL_DIM) // len(REGIONS)
        return feats[dim:2 * dim]

    def features_of_photo(self, photo: Image.Image) -> np.ndarray:
        """features() of the card in a photo, found as a read finds it."""
        from app.cardcrop import best_view, card_or_area

        return self.features(best_view(card_or_area(photo)))

    def scores_from_features(self, feats: np.ndarray, card: Image.Image | None = None) -> dict[str, float]:
        """Scores rarities directly from a pre-computed features() vector."""
        classes, weight, bias = self._current_head()
        if card is not None and weight.shape[1] == feats.shape[0] + FFT_FOIL_DIM:
            feats = np.concatenate([feats, fft_foil_features(card)], axis=0)
        if weight.shape[1] != feats.shape[0]:
            return {}
        logits = weight @ feats + bias
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {c: round(float(s), 4) for c, s in zip(classes, p)}

    def scores(self, card: Image.Image) -> dict[str, float]:
        """Each rarity the model knows, with how likely the card is to be it."""
        return self.scores_from_features(self.features(card), card=card)


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / BACKBONE).exists() and (model_dir / HEAD).exists()
