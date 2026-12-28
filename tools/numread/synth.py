"""Generates realistic synthetic RGB card-number regions (synth_regions.npy, synth_labels.json) for numread.

Why synthetic data matters here:
- Breaks BiLSTM sequence memorization: 50% of labels are uniformly random alphanumeric strings matching Yu-Gi-Oh!
  number shapes (including rare/confusable chars like 0/O/Q/D, 1/I/L/T, 5/S, 8/B, G/6, M/N), and 50% are real printed
  numbers sampled uniformly across all ~295k entries in iris.db.
- Covers dark/Xyz/Link white-on-black text, metallic/gold low-contrast foil print, and varied TCG/OCG serif & sans
  fonts rendered onto real card-frame textures extracted from official scans.

    uv run python tools/numread/synth.py ~/iris-train ~/iris-train/numread --count 16000
"""

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ALPHABET, BAND, REGION, REGION_SIZE, printed

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

FONT_PATHS = [
    # macOS serif & sans
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/PTSerif.ttc",
    "/System/Library/Fonts/Supplemental/Baskerville.ttc",
    "/System/Library/Fonts/Palatino.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next Condensed.ttc",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    # Linux (Arch / Omarchy) serif & sans
    "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/noto/NotoSerif-Medium.ttf",
    "/usr/share/fonts/noto/NotoSerif-SemiBold.ttf",
    "/usr/share/fonts/noto/NotoSerif-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Medium.ttf",
    "/usr/share/fonts/noto/NotoSans-SemiBold.ttf",
    "/usr/share/fonts/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSansNarrow-Regular.ttf",
    "/usr/share/fonts/gsfonts/NimbusRoman-Regular.otf",
    "/usr/share/fonts/gsfonts/NimbusRoman-Bold.otf",
    "/usr/share/fonts/gsfonts/NimbusSans-Regular.otf",
    "/usr/share/fonts/gsfonts/NimbusSansNarrow-Regular.otf",
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]

# Typical Yu-Gi-Oh! card frame colours (RGB) for synthetic fallback & dark/Xyz/Link oversampling.
FRAME_PALETTES = [
    (200, 152, 92),   # Effect monster
    (218, 192, 118),  # Normal monster
    (38, 146, 134),   # Spell
    (176, 82, 132),   # Trap
    (142, 94, 166),   # Fusion
    (226, 226, 224),  # Synchro
    (26, 26, 30),     # Xyz (dark -> white text!)
    (34, 34, 40),     # Xyz charcoal
    (28, 92, 162),    # Link
    (112, 146, 198),  # Ritual
    (194, 168, 96),   # Gold Rare border
]


def load_fonts() -> list[dict[int, ImageFont.FreeTypeFont]]:
    loaded = []
    for p in FONT_PATHS:
        if Path(p).exists():
            try:
                loaded.append({sz: ImageFont.truetype(p, sz) for sz in range(11, 21)})
            except Exception:
                pass
    if not loaded:
        raise RuntimeError("No usable TrueType fonts found for synthetic generation.")
    return loaded


def sample_backgrounds(scans_dir: Path, limit: int = 800) -> list[tuple[np.ndarray, bool]]:
    """Extracts clean card-frame region patches from real scans (or scan_regions.npy if scans/ isn't present)."""
    paths = sorted(scans_dir.glob("*.webp")) if scans_dir.exists() else []
    random.Random(42).shuffle(paths)
    rh, rw = REGION_SIZE
    rl, rt, rr, rb = REGION
    bgs = []
    for p in paths[:limit]:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        crop = im.crop((round(0.08 * w), round(rt * h), round(0.55 * w), round(rb * h)))
        arr = np.asarray(crop.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.uint8)
        luma = float(arr[rh // 3:2 * rh // 3, rw // 3:].mean())
        bgs.append((arr, luma < 85.0))
    if not bgs and (npy := scans_dir.parent / "scan_regions.npy").exists():
        regs = np.load(npy, mmap_mode="r")
        idxs = list(range(len(regs)))
        random.Random(42).shuffle(idxs)
        for i in idxs[:limit]:
            # Take the clean left strip (before the right-aligned set number) and stretch across rw
            r = np.asarray(regs[i])
            clean_strip = cv2.resize(r[:, :rw // 3], (rw, rh), interpolation=cv2.INTER_LINEAR)
            luma = float(clean_strip[rh // 3:2 * rh // 3].mean())
            bgs.append((clean_strip, luma < 85.0))
    return bgs


def load_db_labels(db_path: Path) -> list[str]:
    """Uniform pool of real printed card numbers across all sets in iris.db."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    seen = set()
    for number, region in db.execute(
            "SELECT c.number, l.region FROM cards c JOIN lists l ON l.id = c.list_id WHERE l.set_code != 'CUSTOM'"):
        lbl = printed(number, region)
        if lbl and "-" in lbl and 5 <= len(lbl) <= 12 and all(c in ALPHABET for c in lbl):
            seen.add(lbl)
    return sorted(seen)


def random_label(rng: random.Random) -> str:
    """Uniformly random alphanumeric string shaped like a Yu-Gi-Oh! card number (no set-code prior)."""
    style = rng.random()
    prefix_len = rng.choice([3, 3, 4, 4, 4, 2, 5])
    prefix = "".join(rng.choice(CHARS) for _ in range(prefix_len))
    if style < 0.50:  # standard: XXXX-LLDDD or XXXX-LLADD (e.g. Q7X9-KZ048, 15AX-KRY59)
        reg = "".join(rng.choice(LETTERS) for _ in range(2))
        tail = "".join(rng.choice(CHARS if i == 0 and rng.random() < 0.35 else DIGITS) for i in range(3))
        return f"{prefix}-{reg}{tail}"
    if style < 0.72:  # single-letter region: XXX-LDDD (e.g. LOB-K125, BIK-S041)
        reg = rng.choice(LETTERS)
        tail = "".join(rng.choice(DIGITS) for _ in range(3))
        return f"{prefix}-{reg}{tail}"
    if style < 0.86:  # old no-region: XXX-DDD (e.g. SDK-024, LOB-001)
        tail = "".join(rng.choice(DIGITS) for _ in range(rng.choice([2, 3, 3])))
        return f"{prefix}-{tail}"
    # promo / special: XXXX-LLAAA or XXXX-LLAA1 (e.g. LGB1-KRGE1, 15AY-KRTKN)
    tail_len = rng.choice([4, 5])
    tail = "".join(rng.choice(CHARS) for _ in range(tail_len))
    return f"{prefix}-{tail}"


def _make_frame_bg(rng: random.Random, bgs: list[tuple[np.ndarray, bool]]) -> tuple[np.ndarray, bool]:
    rh, rw = REGION_SIZE
    if bgs and rng.random() < 0.72:
        arr, is_dark = bgs[rng.randrange(len(bgs))]
        arr = arr.copy()
        if rng.random() < 0.5:
            arr = arr[:, ::-1].copy()
        # Subtle hue/brightness jitter
        scale = rng.uniform(0.85, 1.15)
        shift = np.array([rng.uniform(-12, 12) for _ in range(3)], dtype=np.float32)
        arr = np.clip(arr.astype(np.float32) * scale + shift, 0, 255).astype(np.uint8)
        return arr, is_dark

    # Procedural card frame texture (ensures generous dark Xyz / Link / Synchro / Gold coverage)
    base = np.array(rng.choice(FRAME_PALETTES), dtype=np.float32)
    base = np.clip(base + np.array([rng.uniform(-18, 18) for _ in range(3)]), 8, 248)
    is_dark = float(base.mean()) < 95.0
    tex = np.tile(base, (rh, rw, 1))
    # Subtle mottled parchment/cardboard grain
    noise = cv2.resize(np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 12), (rh // 4, rw // 4, 3)).astype(np.float32), (rw, rh))
    tex = np.clip(tex + noise, 0, 255).astype(np.uint8)
    # Artwork box bottom border above the set number & effect box top border below it
    art_y = int(rh * rng.uniform(0.20, 0.34))
    box_y = int(rh * rng.uniform(0.62, 0.76))
    border_col = tuple(int(c) for c in np.clip(base * (1.45 if is_dark else 0.55), 10, 245))
    cv2.rectangle(tex, (0, 0), (int(rw * rng.uniform(0.82, 0.94)), art_y),
                  tuple(int(rng.uniform(20, 230)) for _ in range(3)), -1)
    cv2.line(tex, (0, art_y), (rw, art_y), border_col, rng.choice([1, 2]))
    cv2.line(tex, (0, box_y), (rw, box_y), border_col, rng.choice([1, 2]))
    # Outer dark/grey card margin on the far right
    rim_x = int(rw * rng.uniform(0.87, 0.95))
    tex[:, rim_x:] = np.clip(np.array([rng.uniform(25, 85)] * 3), 0, 255).astype(np.uint8)
    return tex, is_dark


def render_one(label: str, rng: random.Random, fonts: list[dict[int, ImageFont.FreeTypeFont]],
               bgs: list[tuple[np.ndarray, bool]]) -> np.ndarray:
    bg, is_dark = _make_frame_bg(rng, bgs)
    rh, rw = REGION_SIZE
    rl, rt, rr, rb = REGION
    # Band pixel bounds inside REGION
    bx0 = (BAND[0] - rl) / (rr - rl) * rw
    by0 = (BAND[1] - rt) / (rb - rt) * rh
    bx1 = (BAND[2] - rl) / (rr - rl) * rw
    by1 = (BAND[3] - rt) / (rb - rt) * rh

    font_family = rng.choice(fonts)
    font_size = rng.randint(12, 18)
    font = font_family[font_size]
    tracking = rng.uniform(-0.5, 1.2)

    # Measure text width with optional tracking
    widths = [font.getlength(c) for c in label]
    total_w = sum(widths) + tracking * max(0, len(label) - 1)
    max_w = (bx1 - bx0) * 0.88
    while total_w > max_w and font_size > 11:
        font_size -= 1
        font = font_family[font_size]
        widths = [font.getlength(c) for c in label]
        total_w = sum(widths) + tracking * max(0, len(label) - 1)

    # Right-aligned inside BAND (matching real Yu-Gi-Oh! cards, with slight horizontal & vertical variation)
    right_anchor = bx1 - rng.uniform(0.05, 0.22) * (bx1 - bx0)
    x = max(bx0 + 3.0, right_anchor - total_w)
    y = by0 + (by1 - by0) * rng.uniform(0.28, 0.56) - font_size * 0.55

    # Ink colour: dark ink on light frames, white/silver/cream on dark Xyz frames, or metallic silver/gold foil
    foil_sheen = False
    if is_dark or rng.random() < 0.08:
        v = rng.randint(200, 252)
        ink = (v, v, rng.randint(max(180, v - 15), 255))
    elif rng.random() < 0.14:  # metallic silver or gold foil print (low contrast + directional specular gradient)
        foil_sheen = True
        if rng.random() < 0.5:
            v = rng.randint(155, 225)
            ink = (v, v, min(255, v + rng.randint(0, 14)))
        else:
            ink = (rng.randint(175, 235), rng.randint(145, 200), rng.randint(60, 120))
    elif rng.random() < 0.12:  # low-contrast faint grey print
        v = rng.randint(60, 115)
        ink = (v, v, v)
    else:
        v = rng.randint(8, 58)
        ink = (v + rng.randint(-4, 4), v + rng.randint(-4, 4), v + rng.randint(-4, 4))
    ink = tuple(max(0, min(255, c)) for c in ink)

    # Draw on an alpha overlay so ink blends smoothly with sub-pixel realism & slight opacity variation
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    alpha = rng.randint(155, 230) if foil_sheen else rng.randint(175, 255)
    cx = x
    for ch, cw in zip(label, widths):
        c_ink = ink
        if foil_sheen:
            # Metallic sheen varies brightness across the width of the set number
            t = (cx - x) / max(1.0, total_w)
            boost = int(rng.uniform(-35, 45) * np.sin(np.pi * t + rng.uniform(0, 1.5)))
            c_ink = tuple(max(0, min(255, c + boost)) for c in ink)
        draw.text((cx, y + rng.uniform(-0.3, 0.3)), ch, font=font, fill=(*c_ink, alpha))
        cx += cw + tracking

    # 15% Pendulum bottom-left layout: left-aligned near bottom edge with 8-digit passcode below and ATK/DEF right.
    if rng.random() < 0.15:
        p_font = rng.choice(fonts)[rng.randint(10, 13)]
        passcode = f"{rng.randint(10000000, 99999999)}"
        draw.text((max(4.0, x - rng.uniform(0, 10)), min(rh - 16.0, y + font_size + rng.uniform(4, 12))),
                  passcode, font=p_font, fill=(*ink, rng.randint(150, 235)))
    elif rng.random() < 0.35:
        # Occasionally add faint "1st Edition" on the far left of REGION so edge-bleed doesn't confuse the model
        ed_font = rng.choice(fonts)[rng.randint(11, 14)]
        draw.text((rng.uniform(4, max(6, bx0 - 25)), y), "1st Edition", font=ed_font, fill=(*ink, rng.randint(140, 230)))

    # Slight print softness before compositing
    comp = Image.alpha_composite(Image.fromarray(bg, "RGB").convert("RGBA"), overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="Iris data dir containing iris.db")
    ap.add_argument("out", type=Path, help="numread cache dir (with scans/)")
    ap.add_argument("--count", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fonts = load_fonts()
    bgs = sample_backgrounds(args.out.expanduser() / "scans")
    db_labels = load_db_labels(args.data.expanduser() / "iris.db")
    print(f"Loaded {len(fonts)} fonts, {len(bgs)} real frame patches, {len(db_labels)} unique DB numbers", flush=True)

    regions = np.empty((args.count, REGION_SIZE[0], REGION_SIZE[1], 3), dtype=np.uint8)
    labels: list[str] = []
    for i in range(args.count):
        lbl = random_label(rng) if (i % 2 == 0 or not db_labels) else rng.choice(db_labels)
        regions[i] = render_one(lbl, rng, fonts, bgs)
        labels.append(lbl)
        if (i + 1) % 4000 == 0:
            print(f"  rendered {i + 1}/{args.count}", flush=True)

    out = args.out.expanduser()
    np.save(out / "synth_regions.npy", regions)
    (out / "synth_labels.json").write_text(json.dumps(labels))
    print(f"Wrote {out / 'synth_regions.npy'} ({regions.nbytes / 1e6:.0f} MB) and {len(labels)} labels", flush=True)


if __name__ == "__main__":
    main()
