"""Finds a card in a photo and straightens it into a flat, upright card image."""

import functools
import os
import threading
from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image, ImageOps

from app import onnxrun
from app.ml import MEAN as ML_MEAN, MODEL_DIR, STD as ML_STD, THREADS as ML_THREADS

CARD_RATIO = 86 / 59
DETECT_SIZE = 600
MIN_AREA = 0.08
MAX_AREA = 0.97
# Room left round a card's rough area, as a fraction of its size.
AREA_PAD = 0.08
RATIO_SLACK = 0.22
EDGE_MARGIN = 0.01
MIN_FILL = 0.9
OPEN_SIZES = (0.01, 0.04, 0.08)
MAX_SIDE_SKEW = 0.25
MAX_CORNER_SKEW_DEG = 8
# ML 4-corner fallback (used only when classical masks miss sleeved/glare/binder cards).
ML_MODEL_PATH = MODEL_DIR / "cardcrop.onnx"
ML_SIZE = 256
ML_MIN_PROB = 0.7
ML_MAX_SIDE_SKEW = 0.35
ML_MAX_CORNER_SKEW_DEG = 18
# Edge refinement, as fractions of the card's short side.
EDGE_SEARCH_IN = 0.005
EDGE_SEARCH_OUT = 0.06
EDGE_FALLBACK = 0.012
EDGE_SAMPLES = 40
EDGE_MIN_STEP = 3.0
# Margin left around the straightened card, as a fraction of its width. The edge search stops at the coloured frame,
# so this must also cover the thin outer rim past it (about 3.5%) for the whole card and its rounded corners to show.
CROP_MARGIN = 0.055

_ml_lock = threading.Lock()


@functools.cache
def _load_ml():
    return onnxrun.session(ML_MODEL_PATH, ML_THREADS) if ML_MODEL_PATH.exists() else None


def ml_session():
    """The corner model's session, loaded on first use (the reader loads it at start); None when it's turned off or
    not shipped."""
    return None if os.environ.get("IRIS_ML_CROP") == "0" else _load_ml()


def _valid_ml_quad(quad: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Validates a predicted 4-corner quad geometrically so non-cards and wrong shapes are rejected."""
    q = _order_corners(quad.astype(np.float32))
    if not cv2.isContourConvex(q):
        return None
    area = cv2.contourArea(q)
    if not 0.06 <= area / (w * h) <= 0.98:
        return None
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 20:
        return None
    if max(abs(lengths[0] - lengths[2]) / max(lengths[0], lengths[2]),
           abs(lengths[1] - lengths[3]) / max(lengths[1], lengths[3])) > ML_MAX_SIDE_SKEW:
        return None
    cosines = np.einsum("ij,ij->i", edges, np.roll(edges, 1, axis=0)) / (lengths * np.roll(lengths, 1))
    if np.abs(cosines).max() > np.sin(np.radians(ML_MAX_CORNER_SKEW_DEG)):
        return None
    side_a = (lengths[0] + lengths[2]) / 2
    side_b = (lengths[1] + lengths[3]) / 2
    ratio_error = abs(max(side_a, side_b) / min(side_a, side_b) - CARD_RATIO) / CARD_RATIO
    if ratio_error > RATIO_SLACK:
        return None
    if side_a > side_b:
        q = np.roll(q, -1, axis=0)
    return q


def _ml_corners(rgb: np.ndarray) -> np.ndarray | None:
    """Runs the tiny 4-corner ONNX detector on a letterboxed RGB image and returns validated corners or None."""
    session = ml_session()
    if session is None:
        return None
    h, w = rgb.shape[:2]
    scale = ML_SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (ML_SIZE - nw) // 2, (ML_SIZE - nh) // 2
    canvas = np.full((ML_SIZE, ML_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    x = ((canvas.astype(np.float32) / 255.0 - ML_MEAN) / ML_STD).transpose(2, 0, 1)[None]
    with _ml_lock:
        out = session.run(None, {"image": np.ascontiguousarray(x, dtype=np.float32)})[0][0]
    prob = 1.0 / (1.0 + float(np.exp(-np.clip(out[8], -20, 20))))
    if prob < ML_MIN_PROB:
        return None
    pts = out[:8].reshape(4, 2) * ML_SIZE
    pts = (pts - np.array([pad_x, pad_y], dtype=np.float32)) / scale
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    valid = _valid_ml_quad(pts, w, h)
    return _refine_ml_quad_lab(rgb, valid) if valid is not None else None


def _refine_ml_quad_lab(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Tight-window LAB-gradient edge snap for ML corners (works on dark backs & low-saturation cards where HSV fails).
    Falls back to the unrefined quad if any edge lacks strong gradient support or fails geometric validation."""
    h, w = rgb.shape[:2]
    short = float(min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
    if short < 60:
        return quad
    half_win = 0.025 * short
    offsets = np.arange(-half_win, half_win + 0.25, 0.5, dtype=np.float32)
    centre = quad.mean(axis=0)
    t_vals = np.linspace(0.15, 0.85, 32)
    lines = []
    moved_any = False
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        if np.dot((a + b) / 2 - centre, normal) < 0:
            normal = -normal
        along = a + np.outer(t_vals, b - a)
        points = along[:, None, :] + offsets[None, :, None] * normal
        px = points[..., 0].astype(np.float32)
        py = points[..., 1].astype(np.float32)
        x0, x1 = max(0, int(np.floor(px.min())) - 2), min(w, int(np.ceil(px.max())) + 3)
        y0, y1 = max(0, int(np.floor(py.min())) - 2), min(h, int(np.ceil(py.max())) + 3)
        if x1 - x0 < 5 or y1 - y0 < 5:
            lines.append((a, direction))
            continue
        sub_lab = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
        sub_lab = cv2.GaussianBlur(sub_lab, (3, 3), 0)
        # Sample all 3 LAB channels along each normal ray and take step magnitude across the edge.
        prof = np.stack([
            cv2.remap(sub_lab[:, :, ch], px - x0, py - y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for ch in range(3)
        ], axis=-1)
        steps = np.linalg.norm(np.diff(prof, axis=1), axis=-1)
        peak = steps.argmax(axis=1)
        strong = steps[np.arange(len(steps)), peak] >= 6.0
        if strong.mean() >= 0.55:
            edge = points[strong, peak[strong]].astype(np.float32)
            fit = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((fit[2:], fit[:2]))
            moved_any = True
        else:
            lines.append((a, direction))
    if not moved_any:
        return quad
    try:
        snapped = np.array([_intersect(*lines[i - 1], *lines[i]) for i in range(4)], dtype=np.float32)
    except np.linalg.LinAlgError:
        return quad
    snapped[:, 0] = np.clip(snapped[:, 0], 0, w - 1)
    snapped[:, 1] = np.clip(snapped[:, 1], 0, h - 1)
    if np.linalg.norm(snapped - quad, axis=1).max() > 0.03 * short:
        return quad
    checked = _valid_ml_quad(snapped, w, h)
    return checked if checked is not None else quad


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Orders four points clockwise as top-left, top-right, bottom-right, bottom-left around their centroid
    so 45-degree tilted cards never duplicate a corner."""
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    q = pts[np.argsort(angles)]
    tl = int(np.argmin(q.sum(axis=1)))
    return np.roll(q, -tl, axis=0).astype(np.float32)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fills every region the background can't reach from the image border."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    outside = padded.copy()
    cv2.floodFill(outside, None, (0, 0), 255)
    return (padded | cv2.bitwise_not(outside))[1:-1, 1:-1]


def _raw_masks(small: np.ndarray):
    """Yields rough card masks: the card is more colourful or brighter than the table, or bounded by strong edges."""
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for signal in (sat, cv2.multiply(sat, val, scale=1 / 255), val):
        signal = cv2.GaussianBlur(signal, (5, 5), 0)
        _, mask = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), kernel)
    yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)


def _masks(small: np.ndarray):
    """Yields hole-filled masks, each also opened at a few strengths to cut thin bridges to the table."""
    size = max(small.shape[:2])
    for mask in _raw_masks(small):
        mask = _fill_holes(mask)
        for frac in OPEN_SIZES:
            k = max(3, round(size * frac)) | 1
            yield cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _score(contour: np.ndarray, w: int, h: int) -> tuple[float, np.ndarray] | None:
    """Scores how card-like a contour is (higher is better), with its ordered corners."""
    quad = _order_corners(_quad_from_contour(contour))
    quad_area = cv2.contourArea(quad)
    if not MIN_AREA <= quad_area / (w * h) <= MAX_AREA:
        return None
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    fill = hull_area / quad_area
    if not MIN_FILL <= fill <= 1 / MIN_FILL:
        return None
    margin = EDGE_MARGIN * max(w, h)
    on_edge = ((quad < margin) | (quad > np.array([w, h]) - margin)).any(axis=1).sum()
    if on_edge > 1:
        return None
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) == 0:
        return None
    if max(abs(lengths[0] - lengths[2]) / max(lengths[0], lengths[2]), abs(lengths[1] - lengths[3]) / max(lengths[1], lengths[3])) > MAX_SIDE_SKEW:
        return None
    cosines = np.einsum("ij,ij->i", edges, np.roll(edges, 1, axis=0)) / (lengths * np.roll(lengths, 1))
    if np.abs(cosines).max() > np.sin(np.radians(MAX_CORNER_SKEW_DEG)):
        return None
    side_a = (lengths[0] + lengths[2]) / 2
    side_b = (lengths[1] + lengths[3]) / 2
    ratio_error = abs(max(side_a, side_b) / min(side_a, side_b) - CARD_RATIO) / CARD_RATIO
    if ratio_error > RATIO_SLACK:
        return None
    if side_a > side_b:
        quad = np.roll(quad, -1, axis=0)
    return (1 - abs(1 - fill)) * (1 - ratio_error) - 0.1 * on_edge, quad


Box = tuple[float, float, float, float]


def _detect(img: Image.Image) -> tuple[np.ndarray | None, Box | None, Box | None, np.ndarray | None, bool]:
    """One look at the card masks for every answer, in image pixels: the card's four corners when its outline is found
    confidently (else None); the box (x, y, width, height) round the biggest card-coloured patch (else None); the box
    round the patch most like a card, clear of the photo's edges, else that same biggest box; the decoded RGB array
    when corners were refined so _straighten_rgb needn't copy img again; and whether the corners are the corner model's.

    A sleeved card's patch often runs into the table, and the biggest patch is then far bigger than the card: the
    card-shaped one puts its parts where they usually are, while the biggest still holds it when that one is wrong."""
    scale = DETECT_SIZE / max(img.size)
    small = np.asarray(img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.BILINEAR))
    h, w = small.shape[:2]

    best = None
    box = None
    # The patch shaped most like a portrait card, with how far its shape is off.
    shaped: tuple[float, Box] | None = None
    margin = EDGE_MARGIN * max(w, h)
    for mask in _masks(small):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        biggest = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        if biggest:
            x, y, bw, bh = cv2.boundingRect(biggest[0])
            if MIN_AREA <= bw * bh / (w * h) <= MAX_AREA:
                if box is None or bw * bh > box[2] * box[3]:
                    box = (x, y, bw, bh)
                off = abs(bh / bw - CARD_RATIO) / CARD_RATIO
                inside = x > margin and y > margin and x + bw < w - margin and y + bh < h - margin
                if inside and off <= RATIO_SLACK and (shaped is None or off < shaped[0]):
                    shaped = (off, (x, y, bw, bh))
        for contour in biggest:
            scored = _score(contour, w, h)
            if scored and (best is None or scored[0] > best[0]):
                best = scored
    card_box = shaped[1] if shaped else box
    from_ml = False
    if best is not None:
        rgb = np.asarray(img)
        corners = _to_outer_edge_rgb(rgb, best[1] / scale)
    elif ml_session() is not None:
        rgb = np.asarray(img)
        corners = _ml_corners(rgb)
        from_ml = corners is not None
        if corners is None:
            rgb = None
    else:
        rgb, corners = None, None
    return (corners, tuple(v / scale for v in box) if box else None,
            tuple(v / scale for v in card_box) if card_box else None, rgb, from_ml)


def _area(img: Image.Image, box: Box | None) -> Image.Image:
    if box is None:
        return img
    x, y, bw, bh = box
    return img.crop((round(max(0, x - AREA_PAD * bw)), round(max(0, y - AREA_PAD * bh)),
                     round(min(img.width, x + bw * (1 + AREA_PAD))), round(min(img.height, y + bh * (1 + AREA_PAD)))))


def _rough_card(img: Image.Image, box: Box | None) -> Image.Image | None:
    """The box round the card-coloured patch, stretched to a card's shape with _straighten_rgb's margin: near enough to
    the card, when it sits square in the photo, to read it where its parts usually are."""
    if box is None:
        return None
    x, y, bw, bh = box
    width = round(bw)
    rough = img.crop((round(x), round(y), round(x + bw), round(y + bh))).resize(
        (width, round(width * CARD_RATIO)), Image.Resampling.BICUBIC)
    return ImageOps.expand(rough, round(width * CROP_MARGIN), fill=(0, 0, 0))


def finds(img: Image.Image) -> Iterator[tuple[Image.Image | None, Image.Image | None, Image.Image | None]]:
    """The ways to see the card in a photo, best first, each worked out only when asked for, from one look at it:
    (the straightened card, None, None) when its outline is found, else (None, the area round the card, the rough card
    or None). An outline is sometimes found round only part of the card (its text box, say), so after it come the
    corner model's outline, when it differs, and (None, None, the rough card): without the area round it, as text
    searched for there found nothing more on the binder's photos."""
    corners, box, card_box, rgb, from_ml = _detect(img)
    if corners is None:
        yield None, _area(img, box), _rough_card(img, card_box)
        return
    yield _straighten_rgb(rgb, corners), None, None
    if not from_ml and ml_session() is not None:
        ml = _ml_corners(rgb)
        if ml is not None and np.abs(_order_corners(ml) - _order_corners(corners)).max() > 0.05 * min(img.size):
            yield _straighten_rgb(rgb, ml), None, None
    if (rough := _rough_card(img, card_box)) is not None:
        yield None, None, rough


def card_or_area(img: Image.Image) -> tuple[Image.Image | None, Image.Image | None, Image.Image | None]:
    """finds()'s first: the straightened card, else the area round it and the rough card."""
    return next(finds(img))


def best_view(found: tuple) -> Image.Image:
    """The best image of the card card_or_area found: straightened, else the rough box round it, else the area."""
    card, area, rough = found
    return card or rough or area


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def strips(card: np.ndarray, tops: tuple[float, ...], height: float, left: float, right: float) -> list[np.ndarray]:
    """Bands across a card image (RGB), as fractions of its width and height, with the contrast evened out for OCR.
    Every band is the same size, so the OCR reads them in one batch."""
    h, w = card.shape[:2]
    tall = int(h * height)
    out = []
    for top in tops:
        band = card[int(h * top):int(h * top) + tall, int(w * left):int(w * right)]
        grey = _CLAHE.apply(cv2.cvtColor(band, cv2.COLOR_RGB2GRAY))
        out.append(cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB))
    return out


def _intersect(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> np.ndarray:
    t = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)[0]
    return p1 + t * d1


def _to_outer_edge_rgb(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Pushes each side out to the card's real edge, converting and blurring only the thin strip round each side."""
    h, w = rgb.shape[:2]
    short = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    offsets = np.arange(-EDGE_SEARCH_IN * short, EDGE_SEARCH_OUT * short, 0.5, dtype=np.float32)
    centre = quad.mean(axis=0)
    t_vals = np.linspace(0.15, 0.85, EDGE_SAMPLES)
    full_blur: np.ndarray | None = None
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        direction = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        if np.dot((a + b) / 2 - centre, normal) < 0:
            normal = -normal
        along = a + np.outer(t_vals, b - a)
        points = along[:, None, :] + offsets[None, :, None] * normal
        px = points[..., 0].astype(np.float32)
        py = points[..., 1].astype(np.float32)
        x0, x1 = int(np.floor(px.min())) - 2, int(np.ceil(px.max())) + 3
        y0, y1 = int(np.floor(py.min())) - 2, int(np.ceil(py.max())) + 3
        if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
            sub_sat = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)[:, :, 1]
            sub_blur = cv2.GaussianBlur(sub_sat, (3, 3), 0).astype(np.float32)
            profiles = cv2.remap(sub_blur, px - x0, py - y0, cv2.INTER_LINEAR)
        else:
            if full_blur is None:
                full_blur = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1], (3, 3), 0).astype(np.float32)
            profiles = cv2.remap(full_blur, px, py, cv2.INTER_LINEAR)
        steps = np.diff(profiles, axis=1)
        drop = steps.argmin(axis=1)
        strong = -steps[np.arange(len(steps)), drop] > EDGE_MIN_STEP
        if strong.mean() > 0.5:
            edge = points[strong, drop[strong]].astype(np.float32)
            fit = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            direction, point = fit[:2], fit[2:]
        else:
            point = a + EDGE_FALLBACK * short * normal
        lines.append((point, direction))
    return np.array([_intersect(*lines[i - 1], *lines[i]) for i in range(4)], dtype=np.float32)


def _straighten_rgb(rgb: np.ndarray, corners: np.ndarray) -> Image.Image:
    tl, tr, br, bl = corners
    width = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = round(width * CARD_RATIO)
    m = round(width * CROP_MARGIN)
    target = np.array([[m, m], [m + width - 1, m], [m + width - 1, m + height - 1], [m, m + height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    size = (width + 2 * m, height + 2 * m)
    flat = cv2.warpPerspective(rgb, matrix, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(flat)


def crop_card(img: Image.Image) -> Image.Image | None:
    """Returns the straightened card, or None to keep the photo as it is."""
    corners, _, _, rgb, _ = _detect(img)
    return _straighten_rgb(rgb, corners) if corners is not None else None
