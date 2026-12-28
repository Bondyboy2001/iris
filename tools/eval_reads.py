"""Scores the card reader (app/cardread.py) on the binder's own front photos: how many numbers it reads right, wrong or
not at all, which way each was read (the fast reader, the strips, or text search) and how long it took. Run it before
and after a change to the reader, and keep the change only if the score improves.

With --server it scores a running Iris (the Rust server the site uses) by sending it each photo; without, it scores
the Python reader in app/, which the training scripts share but the site doesn't run.

    uv run python tools/eval_reads.py ~/iris-train --server http://127.0.0.1:8765 --out after.json

Needs a copy of Iris's data folder (iris.db and photos/originals/), as tools/train_rarity.py describes:

    uv run python tools/eval_reads.py ~/iris-train --out after.json --compare before.json

The database is copied first, so the data folder is never changed. Custom cards have no number to read, so they're
left out. The rarity model's last layer is fitted to the binder's own photos, so each photo is read with one fitted
without its card's photos (raritylearn's folds), as a card not yet in the binder would be.
"""

import argparse
import collections
import hashlib
import json
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import artmatch, editionread, numread, rarityread, raritylearn
from app.cardread import CardReader, RapidOcr
from app.catalog import Catalog
from app.numbers import parse_number, region_language
from app.photos import ORIGINALS_DIR, PHOTOS_DIR, decode_photo
from app.store import Store


REGIONS = {"en": "EN", "ja": "JP", "ko": "KR"}


def region(number: str) -> str:
    """The printing's region from its number: EN, JP, KR, or other (such as old sets printed without one)."""
    parsed = parse_number(number)
    return REGIONS.get(region_language(parsed.region) if parsed and parsed.region else None, "other")


def score(data: Path, limit: int | None = None, shard: tuple[int, int] = (0, 1), fit_heads: bool = True) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(data / "iris.db", Path(tmp) / "iris.db")
        store = Store(Path(tmp) / "iris.db")

        calls: collections.Counter = collections.Counter()

        class CountingOcr(RapidOcr):
            def read_lines(self, lines):
                calls["strips"] += 1
                return super().read_lines(lines)

            def find_text(self, image):
                calls["find"] += 1
                return super().find_text(image)

        # As the app makes it (app/main.py), so a read does the same work as one from the add screen.
        reader = CardReader(store, CountingOcr, rarityread.RarityModel if rarityread.available() else None,
                            Catalog(store, None).describe,
                            make_numread=numread.NumberModel if numread.available() else None,
                            make_art=artmatch.ArtIndex if artmatch.available() else None,
                            make_edition=editionread.EditionModel if editionread.available() else None)
        reader.warm()
        out = []
        originals = data / PHOTOS_DIR / ORIGINALS_DIR
        custom = {r["id"] for r in store._all("SELECT id FROM lists WHERE set_code = 'CUSTOM'")}
        copies = [c for c in store.all_copies() if c["front_photo"] and c["list_id"] not in custom
                  and (originals / c["front_photo"]).exists()]
        copies = copies[:limit][shard[0]::shard[1]]
        # The rarity head only changes the rarities read, never the number: skip fitting them when only numbers count.
        heads = held_out_heads(store, reader.rarity_model(), originals, copies) if fit_heads else {}
        for copy in copies:
            path, want = originals / copy["front_photo"], copy["number"]
            img = decode_photo(path.read_bytes())
            if heads:
                reader.rarity_model()._current_head = heads[copy["id"]]
            calls.clear()
            start = time.perf_counter()
            got = reader.read(img)
            ms = round((time.perf_counter() - start) * 1000)
            verdict = "right" if got["number"] == want else "wrong" if got["number"] else "unread"
            how = "find" if calls["find"] else "strips" if calls["strips"] else "fast"
            out.append({"photo": path.name, "want": want, "region": region(want), "added": copy["added_at"], "got": got["number"], "raw": got.get("read"),
                        "verdict": verdict, "how": how, "ms": ms})
        return out


def score_server(data: Path, server: str, limit: int | None = None, shard: tuple[int, int] = (0, 1)) -> list[dict]:
    """As score(), but each photo is read by the Iris at server, so the times include sending it there."""
    originals = data / PHOTOS_DIR / ORIGINALS_DIR
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(data / "iris.db", Path(tmp) / "iris.db")
        db = sqlite3.connect(Path(tmp) / "iris.db")
        rows = db.execute("SELECT c.front_photo, c.number, c.added_at FROM copies c JOIN lists l ON l.id = c.list_id "
                          "WHERE c.front_photo IS NOT NULL AND l.set_code != 'CUSTOM' ORDER BY c.id").fetchall()
        db.close()
    rows = [r for r in rows if (originals / r[0]).exists()][:limit][shard[0]::shard[1]]
    out = []
    for photo, want, added in rows:
        request = urllib.request.Request(f"{server.rstrip('/')}/api/read-number", data=(originals / photo).read_bytes(),
                                         headers={"Content-Type": "application/octet-stream"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            got = json.load(response)
        ms = round((time.perf_counter() - start) * 1000)
        verdict = "right" if got["number"] == want else "wrong" if got["number"] else "unread"
        out.append({"photo": photo, "want": want, "region": region(want), "added": added, "got": got["number"],
                    "raw": got.get("read"), "verdict": verdict, "how": "server", "ms": ms})
    return out


def held_out_heads(store: Store, model, originals: Path, copies: list) -> dict:
    """For each copy, its photo's rarity head fitted without its card's photos ({copy id: head getter}); {} without a
    rarity model."""
    if model is None:
        return {}
    titles = {(r["list_id"], r["number"]): r["card_title"] for r in store._all("SELECT list_id, number, card_title FROM cards")}
    card = {c["id"]: titles.get((c["list_id"], c["number"])) or c["number"] for c in copies}
    taught = [c for c in copies if c["rarity"] != "Unknown"]
    X = np.stack([model.features_of_photo(decode_photo((originals / c["front_photo"]).read_bytes())) for c in taught])
    prior = raritylearn.load_prior(model.backbone)
    fold = {c["id"]: int(hashlib.md5(card[c["id"]].encode()).hexdigest(), 16) % raritylearn.FOLDS for c in copies}
    fitted = {}
    for k in range(raritylearn.FOLDS):
        rows = [i for i, c in enumerate(taught) if fold[c["id"]] != k]
        classes, W, b = raritylearn.fit(X[rows], [taught[i]["rarity"] for i in rows], prior=prior)
        fitted[k] = (classes, W, b)
    return {c["id"]: (lambda h=fitted[fold[c["id"]]]: h) for c in copies}


def _counts(results: list[dict]) -> str:
    counts = collections.Counter(r["verdict"] for r in results)
    text = f"{counts['right']} right, {counts['wrong']} wrong, {counts['unread']} unread of {len(results)}"
    # A server doesn't say which of its readers answered.
    if any(r["how"] == "server" for r in results):
        return text
    slow = sum(r["how"] != "fast" for r in results)
    return f"{text}; {slow} ({100 * slow / max(1, len(results)):.1f}%) past the fast reader"


def summary(results: list[dict], since: str | None = None) -> str:
    test = [r for r in results if since and r.get("added", "") >= since]
    tags = (*REGIONS.values(), "other")
    groups = [(f"  test set (added since {since})", test)]
    groups += [(f"  {tag}", [r for r in results if r.get("region") == tag]) for tag in tags]
    groups += [(f"  test {tag}", [r for r in test if r.get("region") == tag]) for tag in tags]
    lines = [_counts(results)]
    lines += [f"{name}: {_counts(rs)}" for name, rs in groups if rs]
    for how in ("fast", "strips", "find", "server"):
        ms = [r["ms"] for r in results if r["how"] == how]
        if ms:
            lines.append(f"  {how}: {len(ms)} reads, median {statistics.median(ms):.0f} ms")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, help="save each photo's result here")
    parser.add_argument("--compare", type=Path, help="an earlier --out to compare with")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--server", help="score the Iris running at this address instead of the Python reader")
    parser.add_argument("--shard", default="0/1", help="K/N: score every Nth photo from the Kth, to run N at once")
    parser.add_argument("--skip-heads", action="store_true", help="don't fit held-out rarity heads (numbers only)")
    parser.add_argument("--merge", type=Path, nargs="+", help="summarise these --out files together instead of scoring")
    parser.add_argument("--since", help="photos added at or after this ISO time are the test set no model was taught")
    args = parser.parse_args()

    if args.merge:
        results = [r for f in args.merge for r in json.loads(f.read_text())]
    else:
        k, n = (int(x) for x in args.shard.split("/"))
        data = args.data.expanduser()
        results = (score_server(data, args.server, args.limit, (k, n)) if args.server
                   else score(data, args.limit, (k, n), fit_heads=not args.skip_heads))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
    print(summary(results, args.since))
    for r in results:
        if r["verdict"] != "right":
            print(f"  {r['verdict']:6} {r['photo']}  want {r['want']}  got {r['got']}  read {r['raw']}  ({r['how']})")
    if args.compare:
        before = {r["photo"]: r for r in json.loads(args.compare.read_text())}
        print("Compared with", args.compare.name, "\n" + summary(list(before.values()), args.since))
        for r in results:
            old = before.get(r["photo"])
            if old and old["verdict"] != r["verdict"]:
                print(f"  {r['photo']}: {old['verdict']} -> {r['verdict']} ({r['want']}, got {r['got']})")


if __name__ == "__main__":
    main()
