"""Training data for the number reader: the RGB band under a card's artwork where its number is printed.

Three sources, all labelled from a copy of Iris's data folder (iris.db and photos/):
- official scans, cached 700px pictures (scans/), each labelled with its card's printed number in its set;
- synthetic bands (synth.py) rendered onto real card-frame textures with random alphanumeric strings + all DB numbers;
- the binder's own front photos, labelled with the printed number of the copy they belong to.

Each card is cut to an RGB region round the band once and cached, so training can jitter the band within it (as the
card is never straightened perfectly) without decoding pictures again.
"""

import json
import sqlite3
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.cardcrop import CROP_MARGIN, best_view, card_or_area
from app.numbers import printed_code, printed_number
from app.numread import ALPHABET, BAND, H, PENDULUM_REGION, REGION, REGION_SIZE, W
from app.photos import decode_photo


def band_in_region() -> np.ndarray:
    """BAND's corners in a cached region's pixels: top-left, top-right, bottom-right, bottom-left."""
    rl, rt, rr, rb = REGION
    h, w = REGION_SIZE
    l, t, r, b = ((BAND[0] - rl) / (rr - rl) * w, (BAND[1] - rt) / (rb - rt) * h,
                  (BAND[2] - rl) / (rr - rl) * w, (BAND[3] - rt) / (rb - rt) * h)
    return np.array([[l, t], [r, t], [r, b], [l, b]], np.float32)


def printed(number: str, region: str) -> str:
    """The number as printed on the card: "LOB-K125" for a Korean LOB card, "AST-KR070" for most, "SDK-024" for old
    sets printed without a region."""
    code = printed_code(number, region)
    return code + ("" if "-" in code else "-") + printed_number(number, region)


def encode(label: str) -> list[int]:
    return [ALPHABET.index(c) + 1 for c in label]


def region_of_card(card: Image.Image, region: tuple[float, float, float, float] = REGION) -> np.ndarray:
    """The cached region of a straightened card (margin included), RGB uint8 (RH, RW, 3)."""
    w, h = card.size
    rl, rt, rr, rb = region
    crop = card.convert("RGB").crop((round(rl * w), round(rt * h), round(rr * w), round(rb * h)))
    return np.asarray(crop.resize(REGION_SIZE[::-1], Image.Resampling.LANCZOS), dtype=np.uint8)


def pendulum_region_of_card(card: Image.Image) -> np.ndarray:
    """The cached bottom-left Pendulum set-number region of a straightened card, RGB uint8 (RH, RW, 3)."""
    return region_of_card(card, PENDULUM_REGION)


def scan_titles(db: sqlite3.Connection) -> dict[str, str]:
    """Each picture's file stem and its card's title. A picture listed under several titles (every token's is also under
    the catch-all "Token (card)") gets the one with the fewest pictures, the most specific."""
    rows = db.execute("SELECT card_title, filename FROM card_images").fetchall()
    sizes: dict[str, int] = {}
    for title, _ in rows:
        sizes[title] = sizes.get(title, 0) + 1
    out: dict[str, str] = {}
    for title, fn in rows:
        stem = fn.rsplit(".", 1)[0]
        if stem not in out or sizes[title] < sizes[out[stem]]:
            out[stem] = title
    return out


def scan_items(db: sqlite3.Connection, scans: Path) -> list[tuple[str, str]]:
    """(scan path, printed number) for each cached scan whose card's number in its set is known and unambiguous."""
    titles = scan_titles(db)
    numbers: dict[tuple, set] = {}
    for code, region, title, number in db.execute(
            "SELECT l.set_code, l.region, c.card_title, c.number FROM cards c JOIN lists l ON l.id = c.list_id "
            "WHERE l.set_code != 'CUSTOM'"):
        numbers.setdefault((code, region, title), set()).add(number)
    out = []
    for path in sorted(scans.glob("*.webp")):
        parts = path.stem.split("-")
        title = titles.get(path.stem)
        if title is None or len(parts) < 3:
            continue
        found = numbers.get((parts[1], parts[2], title), set())
        if len(found) == 1:
            number = found.pop()
            label = printed(number, parts[2])
            if label and all(c in ALPHABET for c in label):
                out.append((str(path), label))
    return out


def photo_items(db: sqlite3.Connection, photos: Path) -> list[dict]:
    """Each copy's front photo, with its number (as Iris knows it), printed number, card and set."""
    out = []
    for r in db.execute(
            "SELECT p.front_photo, p.number, l.region, l.set_code, c.card_title FROM copies p "
            "JOIN lists l ON l.id = p.list_id LEFT JOIN cards c ON c.list_id = p.list_id AND c.number = p.number "
            "WHERE p.front_photo IS NOT NULL AND l.set_code != 'CUSTOM' ORDER BY p.id"):
        photo, number, region, code, title = r
        path = next((p for p in (photos / "originals" / photo, photos / photo) if p.exists()), None)
        label = printed(number, region)
        if path and all(c in ALPHABET for c in label):
            out.append({"photo": photo, "path": str(path), "number": number, "label": label,
                        "card": title or number, "set": code})
    return out


def _scan_region(path: str) -> np.ndarray:
    card = Image.open(path).convert("RGB")
    # Scans are the card alone; a straightened photo has cardcrop's margin round it.
    return region_of_card(ImageOps.expand(card, round(card.width * CROP_MARGIN), fill=(40, 40, 40)))


def _photo_regions(path: str) -> tuple[np.ndarray, np.ndarray, str]:
    """The region of the card in a photo, upright and turned round (a card photographed upside down straightens
    upside down), and how the card was found: "card" (outline), "rough" (the box round it) or "area" (neither)."""
    found = card_or_area(decode_photo(Path(path).read_bytes()))
    kind = "card" if found[0] is not None else "rough" if found[2] is not None else "area"
    view = best_view(found)
    return region_of_card(view), region_of_card(view.rotate(180)), kind


def build(data: Path, out: Path, workers: int = 8, scans_too: bool = True) -> None:
    """Caches every scan's and photo's RGB region, with their labels, in out/. Without scans_too, only the photos'
    (the scans rarely change, the binder's photos grow)."""
    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    scans = scan_items(db, out / "scans") if scans_too else []
    photos = photo_items(db, data / "photos")
    print(f"{len(scans)} labelled scans, {len(photos)} photos", flush=True)
    with Pool(workers) as pool:
        if scans_too:
            regions = pool.map(_scan_region, [p for p, _ in scans], chunksize=32)
            np.save(out / "scan_regions.npy", np.stack(regions))
            (out / "scan_labels.json").write_text(json.dumps([label for _, label in scans]))
        found = pool.map(_photo_regions, [p["path"] for p in photos], chunksize=4)
    np.save(out / "photo_regions.npy", np.stack([f[0] for f in found]))
    np.save(out / "photo_regions_turned.npy", np.stack([f[1] for f in found]))
    (out / "photos.json").write_text(json.dumps([p | {"kind": f[2]} for p, f in zip(photos, found)]))
    print("Cached in", out, flush=True)


def band(region: np.ndarray) -> np.ndarray:
    """The band cut from a region exactly where it should be, as a read cuts it: (H, W, 3) uint8."""
    m = cv2.getPerspectiveTransform(band_in_region(), np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(region, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


if __name__ == "__main__":
    build(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), scans_too="--photos-only" not in sys.argv)
