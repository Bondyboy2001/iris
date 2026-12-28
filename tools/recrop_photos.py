"""Re-straightens stored card photos that were saved uncropped (no card outline found at upload, e.g. before the corner
model shipped), from their kept originals, exactly as save_photo would today. Each replaced photo is first copied to
photos/recrop-backup/, and its smaller copies are removed so they're remade from the new crop.

    python tools/recrop_photos.py /data            # dry run: lists what would change
    python tools/recrop_photos.py /data --apply
"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cardcrop import CARD_RATIO
from app.photos import (ORIGINALS_DIR, PHOTOS_DIR, SIZES, WEBP_METHOD, WEBP_QUALITY, _card_or_photo,
                        _write)

# A stored crop's height/width sits near CARD_RATIO; a photo far from it was kept as the whole upload.
RATIO_SLACK = 0.1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="Iris data dir (holds photos/)")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    photos = args.data / PHOTOS_DIR
    backup = photos / "recrop-backup"

    fixed = failed = 0
    for path in sorted(photos.glob("*.webp")):
        with Image.open(path) as im:
            w, h = im.size
        if abs(h / w - CARD_RATIO) <= RATIO_SLACK:
            continue
        # The kept upload when there is one; else the stored photo, which is that upload uncropped.
        original = photos / ORIGINALS_DIR / path.name
        img, cropped = _card_or_photo((original if original.is_file() else path).read_bytes())
        if not cropped:
            print(f"still no card: {path.name}")
            failed += 1
            continue
        fixed += 1
        print(f"{'recrop' if args.apply else 'would recrop'}: {path.name} {w}x{h} -> {img.width}x{img.height}")
        if args.apply:
            backup.mkdir(exist_ok=True)
            shutil.copy2(path, backup / path.name)
            _write(path, lambda part: img.save(part, "WEBP", quality=WEBP_QUALITY, method=WEBP_METHOD))
            for size in SIZES:
                (photos / size / path.name).unlink(missing_ok=True)
    print(f"{fixed} {'re-cropped' if args.apply else 'to re-crop'}, {failed} left as they are")


if __name__ == "__main__":
    main()
