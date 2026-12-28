"""Fast custom RGB number reader (ONNX) with CTC prefix beam search and exact CTC likelihood scoring.

Runs on the straightened card's set-number band (~15–25 ms on 2 NAS CPU threads for both upright and upside-down),
acting as a fast path ahead of RapidOCR and providing exact CTC candidate scoring for artwork-narrowed recovery.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Collection, Iterable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import ctc_native, onnxrun
from app.ml import MODEL_DIR, THREADS

MODEL_FILE = "numread.onnx"
META_FILE = "numread.json"

# Must stay in sync with tools/numread/data.py.
ALPHABET = "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}
H, W = 96, 224
REGION = (0.38, 0.56, 1.0, 0.86)
REGION_SIZE = (180, 256)  # height, width
BAND = (0.58, 0.64, 0.98, 0.79)
# Pendulum monsters print their set number at the bottom-left (above the passcode, left of ATK/DEF).
PENDULUM_REGION = (0.0, 0.76, 0.56, 1.0)
PENDULUM_BAND = (0.04, 0.835, 0.44, 0.955)
NEG = -1e30

# Default conservative thresholds (overridden by numread.json when exported after held-out calibration).
DEFAULT_MIN_SURE = -0.05
DEFAULT_MIN_GAP = 1.5
# Ultra-confident tier: skips the artwork ConvNeXt check when CTC probability and margin leave zero errors.
DEFAULT_ULTRA_SURE = -0.003
DEFAULT_ULTRA_GAP = 5.0
# Fainter tier, only taken when the artwork index agrees the photo is that card's: on the photos taken after the reader
# was trained, it read 12 more right with none wrong (fitted on the photos before).
DEFAULT_ART_SURE = -0.3
DEFAULT_ART_GAP = 1.5

def _band_warp_matrix(dy: float = 0.0, region: tuple[float, float, float, float] = REGION,
                      band: tuple[float, float, float, float] = BAND) -> np.ndarray:
    rl, rt, rr, rb = region
    rh, rw = REGION_SIZE
    src = np.array([
        [(band[0] - rl) / (rr - rl) * rw, (band[1] + dy - rt) / (rb - rt) * rh],
        [(band[2] - rl) / (rr - rl) * rw, (band[1] + dy - rt) / (rb - rt) * rh],
        [(band[2] - rl) / (rr - rl) * rw, (band[3] + dy - rt) / (rb - rt) * rh],
        [(band[0] - rl) / (rr - rl) * rw, (band[3] + dy - rt) / (rb - rt) * rh],
    ], dtype=np.float32)
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


_BAND_MATRIX = _band_warp_matrix(0.0)
_BAND_SHIFT_UP = _band_warp_matrix(-0.015)
_BAND_SHIFT_DN = _band_warp_matrix(0.015)
_PENDULUM_MATRIX = _band_warp_matrix(0.0, PENDULUM_REGION, PENDULUM_BAND)


def _avg_log_probs(lp_a: np.ndarray, lp_b: np.ndarray) -> np.ndarray:
    """Ensembles two spatially-aligned CTC log-prob matrices in probability space: log(0.5 * (p_a + p_b))."""
    avg = np.logaddexp(lp_a, lp_b) - math.log(2.0)
    # Re-normalise each time-step so probabilities sum strictly to 1.0 for exact CTC scoring.
    m = avg.max(axis=-1, keepdims=True)
    return (avg - (m + np.log(np.exp(avg - m).sum(axis=-1, keepdims=True)))).astype(np.float32)


def _logadd(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def _extract_region(card: Image.Image, rotated: bool = False,
                    region: tuple[float, float, float, float] = REGION) -> np.ndarray:
    rgb = card if card.mode == "RGB" else card.convert("RGB")
    w, h = rgb.size
    rl, rt, rr, rb = region
    if rotated:
        x0, y0, x1, y1 = round(rl * w), round(rt * h), round(rr * w), round(rb * h)
        crop = rgb.crop((w - x1, h - y1, w - x0, h - y0)).transpose(Image.Transpose.ROTATE_180)
    else:
        crop = rgb.crop((round(rl * w), round(rt * h), round(rr * w), round(rb * h)))
    return np.asarray(crop.resize((REGION_SIZE[1], REGION_SIZE[0]), Image.Resampling.LANCZOS), dtype=np.uint8)


_BAND_CLAHE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 4))


def _clahe_band(warped_chw: np.ndarray) -> np.ndarray:
    """Contrast-equalizes only the LAB L-channel of a (3, H, W) float32 RGB band to pull faint silver foil out of glare."""
    rgb_u8 = np.clip(warped_chw.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = _BAND_CLAHE.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float32).transpose(2, 0, 1)


def _warp_band(reg: np.ndarray, matrix: np.ndarray = _BAND_MATRIX) -> np.ndarray:
    warped = cv2.warpPerspective(reg, matrix, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped.astype(np.float32).transpose(2, 0, 1)


def band_array(card: Image.Image, rotated: bool = False) -> np.ndarray:
    """Cuts the set-number band from a straightened card as (3, H, W) float32 RGB in 0–255, matching training."""
    return _warp_band(_extract_region(card, rotated=rotated), _BAND_MATRIX)


def pendulum_band_array(card: Image.Image, rotated: bool = False) -> np.ndarray:
    """Cuts the bottom-left Pendulum set-number band as (3, H, W) float32 RGB in 0–255."""
    return _warp_band(_extract_region(card, rotated=rotated, region=PENDULUM_REGION), _PENDULUM_MATRIX)


_DASH_ID = _CHAR_TO_ID["-"]


def _code_prefixes(codes: Iterable[str]) -> set[tuple[int, ...]]:
    """All valid character-id prefixes (including trailing '-') for a collection of set codes."""
    prefixes: set[tuple[int, ...]] = {()}
    for code in codes:
        up = code.upper()
        if not up or not all(ch in _CHAR_TO_ID for ch in up):
            continue
        ids = tuple(_CHAR_TO_ID[ch] for ch in up)
        for k in range(1, len(ids) + 1):
            prefixes.add(ids[:k])
        prefixes.add(ids + (_DASH_ID,))
    return prefixes


def beam_search(log_probs: np.ndarray, width: int = 8,
                allowed_code_prefixes: set[tuple[int, ...]] | None = None) -> list[tuple[str, float]]:
    """CTC prefix beam search over (T, C) log-probabilities (index 0 = blank).

    When `allowed_code_prefixes` is given, any beam that has not yet emitted '-' (and its first '-' transition)
    is restricted to valid set-code prefixes so faint/glared characters in known set codes don't fall off the beam.
    """
    native = ctc_native.beams(log_probs, width, allowed_code_prefixes)
    if native is not None:
        return native
    lp = log_probs.tolist()
    k = min(6, log_probs.shape[1]) if allowed_code_prefixes is None else min(10, log_probs.shape[1])
    top_all = np.argpartition(-log_probs, k - 1, axis=1)[:, :k].tolist()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG)}
    for col, top in zip(lp, top_all):
        nxt: dict[tuple[int, ...], tuple[float, float]] = defaultdict(lambda: (NEG, NEG))
        for text, (pb, pnb) in beams.items():
            total = _logadd(pb, pnb)
            b, nb = nxt[text]
            nxt[text] = (_logadd(b, total + col[0]), nb)
            in_code = allowed_code_prefixes is not None and _DASH_ID not in text
            for c in top:
                if c == 0:
                    continue
                longer = text + (c,)
                if text and text[-1] == c:
                    if not in_code or longer in allowed_code_prefixes:
                        b2, nb2 = nxt[longer]
                        nxt[longer] = (b2, _logadd(nb2, pb + col[c]))
                    b3, nb3 = nxt[text]
                    nxt[text] = (b3, _logadd(nb3, pnb + col[c]))
                else:
                    if in_code and longer not in allowed_code_prefixes:
                        continue
                    b2, nb2 = nxt[longer]
                    nxt[longer] = (b2, _logadd(nb2, total + col[c]))
        beams = dict(sorted(nxt.items(), key=lambda kv: _logadd(*kv[1]), reverse=True)[:width])
    return [("".join(ALPHABET[c - 1] for c in text), _logadd(*p)) for text, p in beams.items()]


def _ctc_log_probs_batch(log_probs: np.ndarray, texts: list[str]) -> list[float]:
    """Exact CTC log-probabilities for a batch of valid candidate strings."""
    native = ctc_native.likelihoods(log_probs, texts)
    if native is not None:
        return native
    n = len(texts)
    id_lists = [[_CHAR_TO_ID[c] for c in text] for text in texts]
    s_lens = np.array([2 * len(ids) + 1 for ids in id_lists], dtype=np.int64)
    max_s = int(s_lens.max())
    ext = np.zeros((n, max_s), dtype=np.int64)
    skip_mask = np.zeros((n, max_s), dtype=bool)
    for r, ids in enumerate(id_lists):
        s_len = 2 * len(ids) + 1
        ext[r, 1:s_len:2] = ids
        for i in range(2, s_len):
            if ext[r, i] != 0 and ext[r, i] != ext[r, i - 2]:
                skip_mask[r, i] = True

    lp = log_probs.astype(np.float64, copy=False)
    t_len = lp.shape[0]
    alpha = np.full((n, max_s), NEG, dtype=np.float64)
    alpha[:, 0] = lp[0, 0]
    alpha[:, 1] = lp[0, ext[:, 1]]
    prev1 = np.full((n, max_s), NEG, dtype=np.float64)
    prev2 = np.full((n, max_s), NEG, dtype=np.float64)
    best = np.empty((n, max_s), dtype=np.float64)
    tmp = np.empty((n, max_s), dtype=np.float64)

    for t in range(1, t_len):
        prev1[:, 1:] = alpha[:, :-1]
        np.logaddexp(alpha, prev1, out=best)
        prev2[:, 2:] = alpha[:, :-2]
        np.logaddexp(best, prev2, out=tmp)
        np.copyto(best, tmp, where=skip_mask)
        np.add(best, lp[t, ext], out=alpha)

    rows = np.arange(n)
    return np.logaddexp(alpha[rows, s_lens - 1], alpha[rows, s_lens - 2]).tolist()


def ctc_log_prob(log_probs: np.ndarray, text: str) -> float:
    """Exact CTC log-probability P(text | log_probs) (matches -F.ctc_loss)."""
    if not text or not all(c in _CHAR_TO_ID for c in text):
        return NEG
    return _ctc_log_probs_batch(log_probs, [text])[0]


def score_candidates(log_probs: np.ndarray, candidates: Iterable[str]) -> tuple[str | None, float, float]:
    """Scores candidate strings by exact CTC likelihood; returns (best, log_prob_per_char, lead_over_second)."""
    valid = list(dict.fromkeys(c for c in candidates if c and all(ch in _CHAR_TO_ID for ch in c)))
    if not valid:
        return None, NEG, 0.0
    scores = _ctc_log_probs_batch(log_probs, valid)
    order = sorted(range(len(valid)), key=scores.__getitem__, reverse=True)
    best = order[0]
    if scores[best] <= NEG / 2:
        return None, NEG, 0.0
    gap = scores[best] - scores[order[1]] if len(order) > 1 else 20.0
    return valid[best], scores[best] / len(valid[best]), gap


def decode_log_probs(log_probs: np.ndarray, index, owned: Collection[str] = (),
                     width: int = 8,
                     min_sure: float = DEFAULT_MIN_SURE,
                     min_gap: float = DEFAULT_MIN_GAP) -> tuple[str | None, float, float]:
    """CTC beam search -> fuzzy lookup in NumberIndex -> exact CTC rescoring.

    When unconstrained decoding isn't confident and owned set codes exist, also runs a prefix-constrained
    CTC beam search over known owned set codes so faint/glared set codes aren't pruned before lookup.
    """
    texts = beam_search(log_probs, width)
    candidates: list[str] = []
    for text, _ in texts:
        if text:
            candidates.extend(n for _, n in index.match(text, owned)[:5])
    best, sure, gap = score_candidates(log_probs, candidates)
    if (best is None or sure < min_sure or gap < min_gap) and owned:
        known_codes = [c for c in owned if c in getattr(index, "rests", ())]
        if known_codes:
            prefixes = _code_prefixes(known_codes)
            constrained = beam_search(log_probs, width, allowed_code_prefixes=prefixes)
            for text, _ in constrained:
                if text:
                    candidates.extend(n for _, n in index.match(text, owned)[:5])
            best, sure, gap = score_candidates(log_probs, candidates)
    return best, sure, gap


class NumberModel:
    """ONNXRuntime wrapper for models/numread.onnx (2 CPU threads, non-spinning)."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self._session = onnxrun.session(model_dir / MODEL_FILE, THREADS)
        self._lock = threading.Lock()
        meta = onnxrun.thresholds(
            model_dir / META_FILE,
            min_sure=DEFAULT_MIN_SURE,
            min_gap=DEFAULT_MIN_GAP,
            ultra_sure=DEFAULT_ULTRA_SURE,
            ultra_gap=DEFAULT_ULTRA_GAP,
            art_sure=DEFAULT_ART_SURE,
            art_gap=DEFAULT_ART_GAP,
        )
        self.min_sure, self.min_gap = meta["min_sure"], meta["min_gap"]
        self.ultra_sure, self.ultra_gap = meta["ultra_sure"], meta["ultra_gap"]
        self.art_sure, self.art_gap = meta["art_sure"], meta["art_gap"]

    def _run(self, batch: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        with self._lock:
            return self._session.run(None, {"bands": batch})[0]

    def log_probs_both(self, card: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        """Runs upright and 180°-rotated bands in a single batch of 2."""
        out = self._run(np.stack([band_array(card), band_array(card, rotated=True)], axis=0))
        return out[0], out[1]

    def read_oriented(self, card: Image.Image, index,
                      owned: Collection[str] = ()) -> tuple[str | None, float, float, tuple[np.ndarray, np.ndarray | None], bool]:
        """Upright-first fast path (skips 180° rotation when sure); on fallback runs ±1.5% vertical-shift TTA and
        180°-rotated band in one batch of 3. Returns (number, sure, gap, (lp_upright, lp_turned), rotated_180)."""
        reg = _extract_region(card)
        up_band = _warp_band(reg, _BAND_MATRIX)
        lp_up = self._run(up_band[None])[0]
        upright = decode_log_probs(lp_up, index, owned, min_sure=self.min_sure, min_gap=self.min_gap)
        if self.is_confident(*upright):
            return *upright, (lp_up, None), False
        extra = self._run(np.stack([
            _warp_band(reg, _BAND_SHIFT_UP),
            _warp_band(reg, _BAND_SHIFT_DN),
            _clahe_band(up_band),
            band_array(card, rotated=True),
        ], axis=0))
        best_up, best_lp = upright, lp_up
        lp_ens = _avg_log_probs(lp_up, extra[2])
        for lp_s in (lp_ens, extra[0], extra[1], extra[2]):
            cand = decode_log_probs(lp_s, index, owned, min_sure=self.min_sure, min_gap=self.min_gap)
            if (cand[0] is not None, cand[1]) > (best_up[0] is not None, best_up[1]):
                best_up, best_lp = cand, lp_s
        if self.is_confident(*best_up):
            return *best_up, (best_lp, extra[3]), False
        number, sure, gap, rotated = _pick(
            best_up,
            decode_log_probs(extra[3], index, owned, min_sure=self.min_sure, min_gap=self.min_gap),
        )
        return number, sure, gap, (best_lp, extra[3]), rotated

    def read_pendulum_oriented(self, card: Image.Image, index,
                               owned: Collection[str] = ()) -> tuple[str | None, float, float, tuple[np.ndarray, np.ndarray], bool]:
        """Reads the bottom-left Pendulum set-number band upright and 180°-rotated in one batch of 2."""
        out = self._run(np.stack([pendulum_band_array(card), pendulum_band_array(card, rotated=True)], axis=0))
        number, sure, gap, rotated = _pick(
            decode_log_probs(out[0], index, owned, min_sure=self.min_sure, min_gap=self.min_gap),
            decode_log_probs(out[1], index, owned, min_sure=self.min_sure, min_gap=self.min_gap),
        )
        return number, sure, gap, (out[0], out[1]), rotated

    def read_candidates_oriented(self, lps: tuple[np.ndarray, np.ndarray | None],
                                 candidates: Iterable[str]) -> tuple[str | None, float, float, bool]:
        """Exact CTC scoring of narrowed candidates across both orientations; returns (number, sure, gap, rotated)."""
        cand_list = list(candidates)
        up = score_candidates(lps[0], cand_list)
        if lps[1] is None:
            return *up, False
        return _pick(up, score_candidates(lps[1], cand_list))

    def is_confident(self, number: str | None, sure: float, gap: float) -> bool:
        return number is not None and sure >= self.min_sure and gap >= self.min_gap

    def acceptance(self, number: str | None, sure: float, gap: float) -> str | None:
        """How a read may be taken: "take" outright, "if_art" when the artwork index agrees the photo is that card's,
        or None. The fainter art tier is short of is_confident, so only taken with the artwork's say."""
        if self.is_confident(number, sure, gap) and sure >= self.ultra_sure and gap >= self.ultra_gap:
            return "take"
        if self.is_confident(number, sure, gap) or (number is not None and sure >= self.art_sure and gap >= self.art_gap):
            return "if_art"
        return None


def _pick(upright: tuple, turned: tuple) -> tuple[str | None, float, float, bool]:
    """The likelier of the (number, sure, gap) reads of the card upright and upside down, a number before none, then
    the surer, with whether it's the upside-down one."""
    rotated = (turned[0] is not None, turned[1]) > (upright[0] is not None, upright[1])
    return *(turned if rotated else upright), rotated


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / MODEL_FILE).exists()
