"""User-taken front and back card photos, stored in data/photos as straightened WebP files."""

import io
import secrets
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

PHOTOS_DIR = "photos"
ORIGINALS_DIR = "originals"
MAX_WIDTH = 1200
WEBP_QUALITY = 84
WEBP_METHOD = 2
# name: (width, WebP quality); kept in sync with the Rust server's thumbnail sizes.
SIZES = {"thumb": (240, 82), "large": (700, 88), "mid": (400, 86)}


def _write(dest: Path, write) -> None:
    """Writes through a uniquely named .part file so crashes or concurrent writers never leave partial output."""
    part = dest.with_name(f"{dest.name}.{secrets.token_hex(4)}.part")
    write(part)
    part.replace(dest)


def decode_photo(data: bytes) -> Image.Image:
    """Decodes an image upload as an upright RGB image (draft-decoding huge JPEGs); raises ValueError if unreadable."""
    try:
        img = Image.open(io.BytesIO(data))
        if img.format == "JPEG" and max(img.size) > MAX_WIDTH * 2:
            img.draft("RGB", (MAX_WIDTH, MAX_WIDTH * 2))
        img = ImageOps.exif_transpose(img)
        return img if img.mode == "RGB" else img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as err:
        raise ValueError("That file isn't a readable image.") from err


def _card_or_photo(data: bytes, cropped: Image.Image | None = None) -> tuple[Image.Image, bool]:
    """Returns (straightened card or original photo, was_cropped), capped at MAX_WIDTH."""
    if cropped is not None:
        out = cropped
        was_cropped = True
    else:
        from app.cardcrop import crop_card

        img = decode_photo(data)
        card = crop_card(img)
        out = card or img
        was_cropped = card is not None
    if out.width > MAX_WIDTH:
        out = out.resize((MAX_WIDTH, round(out.height * MAX_WIDTH / out.width)), Image.Resampling.LANCZOS)
    return out, was_cropped
