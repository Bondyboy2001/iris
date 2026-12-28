"""Scores artwork matching (app/artmatch.py) on the binder's own front photos: for each one, found and straightened as
a read does, is its card's title the index's top match, or in the top 5? Run it on two model folders to compare an
embedder or index change, and keep the change only if the score improves.

    uv run python tools/eval_art.py ~/iris-train --models models --out art.json

An index built with --photos holds the very photos scored here, so its scores are optimistic.
"""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.artmatch import MODEL_DIR, ArtIndex
from app.cardcrop import best_view, card_or_area
from app.photos import decode_photo
from app.rarityread import RarityModel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="data dir with iris.db and photos/")
    ap.add_argument("--models", type=Path, default=MODEL_DIR)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    data = args.data.expanduser()

    index = ArtIndex(args.models)
    model = RarityModel(args.models)
    print(f"index: {len(index._titles)} prototypes, {len(index._rows)} cards, embedder {index.embedder}", flush=True)

    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT p.front_photo, c.card_title FROM copies p JOIN lists l ON l.id = p.list_id "
        "JOIN cards c ON c.list_id = p.list_id AND c.number = p.number "
        "WHERE p.front_photo IS NOT NULL AND l.set_code != 'CUSTOM' ORDER BY p.id").fetchall()
    if args.limit:
        rows = rows[: args.limit]

    results, top1, top5, indexed, t0 = [], 0, 0, 0, time.monotonic()
    for i, (photo, title) in enumerate(rows, 1):
        # The saved crop first, as the learners read it; the raw upload when only that is kept.
        path = next((q for q in (data / "photos" / photo, data / "photos" / "originals" / photo) if q.exists()), None)
        if path is None:
            continue
        card = best_view(card_or_area(decode_photo(path.read_bytes())))
        hits = [t for t, _ in index.match(card, model, top_k=5)]
        rank = hits.index(title) + 1 if title in hits else None
        top1 += rank == 1
        top5 += rank is not None
        indexed += title in index._rows
        results.append({"photo": photo, "title": title, "rank": rank, "top": hits[:1]})
        if i % 100 == 0:
            print(f"  {i}/{len(rows)} top1={top1} top5={top5}", flush=True)

    n = len(results)
    summary = {"n": n, "top1": top1, "top5": top5, "title_indexed": indexed,
               "seconds_per_photo": round((time.monotonic() - t0) / max(n, 1), 3)}
    print(json.dumps(summary))
    print(f"top-1 {top1 / n:.1%}  top-5 {top5 / n:.1%}  (card in index for {indexed / n:.1%})")
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "results": results}))


if __name__ == "__main__":
    main()
