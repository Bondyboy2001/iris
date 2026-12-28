"""Scores today's reader (RapidOCR strips, then text search round the card when they fail) on the binder's photos, for
the number reader to be compared with: right, wrong (a different card) and unread, per photo, with the time taken.

    uv run python tools/numread/baseline.py ~/iris-train ~/iris-train/numread
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.cardcrop import card_or_area
from app.cardread import SURE_COST, NumberIndex, RapidOcr, best_number, read_photo
from app.photos import decode_photo
from data import photo_items


def known(data: Path) -> tuple[NumberIndex, set[str]]:
    """The index of every known number, and the set codes with a copy in the binder, as a read uses them."""
    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    numbers = [n for (n,) in db.execute(
        "SELECT number FROM cards WHERE list_id NOT IN (SELECT id FROM lists WHERE set_code = 'CUSTOM')")]
    owned = {c for (c,) in db.execute("SELECT DISTINCT l.set_code FROM copies c JOIN lists l ON l.id = c.list_id")}
    return NumberIndex(dict.fromkeys(numbers)), owned


def main(data: Path, out: Path) -> None:
    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    photos = photo_items(db, data / "photos")
    index, owned = known(data)
    ocr = RapidOcr()
    results = {}
    for it in photos:
        img = decode_photo(Path(it["path"]).read_bytes())
        start = time.perf_counter()
        matches: dict = {}
        sure = lambda reads: best_number(reads, index, owned, SURE_COST, matches) is not None
        found = card_or_area(img)
        number = best_number(read_photo(img, ocr, sure, found), index, owned, matches=matches)
        results[it["photo"]] = {"number": number, "seconds": round(time.perf_counter() - start, 3),
                                "kind": "card" if found[0] is not None else "rough" if found[2] is not None else "area"}
    right = sum(results[it["photo"]]["number"] == it["number"] for it in photos)
    unread = sum(results[it["photo"]]["number"] is None for it in photos)
    print(f"{len(photos)} photos: {right} right, {len(photos) - right - unread} wrong, {unread} unread")
    (out / "baseline.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
