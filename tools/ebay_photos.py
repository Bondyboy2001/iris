"""Collects photos of real cards from eBay UK listings, labelled with number, rarity and edition, as extra training data
for the rarity model (tools/train_rarity_prior.py --ebay / tools/finetune_rarity_backbone.py). Sellers' photos are taken
in every light and sleeve, which the binder's few hundred photos and Yugipedia's flat scans don't cover.

By default, searches multi-rarity cards in sets already in the binder. With --all-sets, searches the entire catalog
prioritising the rarest / most under-represented rarities first (preferring single-rarity printings where sellers cannot
mislabel the rarity!) and capping over-represented rarities via --max-per-rarity.

    export EBAY_APP_ID=... EBAY_CERT_ID=...
    uv run python tools/ebay_photos.py ~/iris-train --all-sets --max-per-rarity 500 --limit 1500

Writes ~/iris-train/ebay/<photo>.jpg and ~/iris-train/ebay/labels.json; run again to add to them.
"""

import argparse
import json
import random
import re
import sqlite3
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ebay import FIRST_EDITION, Ebay, is_one_copy, is_rarity, squash

# Rarities worth collecting real seller photos for (matches train_rarity_prior.py + binder classes).
TRACKED_RARITIES = {
    "C", "R", "SR", "UR", "ScR", "UtR", "PScR", "QCScR", "GR", "StR", "PGR",
    "GUR", "GScR", "PlScR", "CR", "EScR", "HGR", "NPR", "MLR", "UPR", "SPR",
    "UScR", "20ScR", "MSR", "SFR", "SP", "SSP",
}


def cards(db: sqlite3.Connection, all_sets: bool = False) -> list[tuple[str, str, list[str]]]:
    """(number, card title, listed rarities) of candidate cards to search on eBay."""
    if all_sets:
        rows = db.execute(
            "SELECT DISTINCT c.number, c.card_title, c.rarities FROM cards c JOIN lists l ON l.id = c.list_id "
            "WHERE l.set_code != 'CUSTOM' AND c.rarities IS NOT NULL ORDER BY c.number"
        ).fetchall()
        out = []
        for n, t, rs in rows:
            rlist = json.loads(rs)
            if rlist and any(r in TRACKED_RARITIES for r in rlist):
                out.append((n, t, rlist))
        return out
    rows = db.execute(
        "SELECT DISTINCT c.number, c.card_title, c.rarities FROM cards c JOIN lists l ON l.id = c.list_id "
        "WHERE l.set_code IN (SELECT DISTINCT l2.set_code FROM copies p JOIN lists l2 ON l2.id = p.list_id) "
        "AND l.set_code != 'CUSTOM' ORDER BY c.number"
    ).fetchall()
    return [(n, t, r) for n, t, rs in rows if len(r := json.loads(rs)) > 1]


def label_of(item: dict, number: str, rarities: list[str]) -> tuple[str, str] | None:
    """(rarity, edition) the listing is surely of, or None. Single-rarity printings don't need the seller to name
    the rarity (100% noise-free rarity label once artwork-verified)."""
    title = item.get("title", "")
    if not is_one_copy(title, number):
        return None
    if len(rarities) == 1:
        return rarities[0], "first" if FIRST_EDITION.search(title) else "unlimited"
    named = [r for r in rarities if is_rarity(title, r, rarities)]
    if len(named) != 1:
        return None
    return named[0], "first" if FIRST_EDITION.search(title) else "unlimited"


def big(url: str) -> str:
    return re.sub(r"s-l\d+\.", "s-l800.", url)


def prioritize(
    candidates: list[tuple[str, str, list[str]]],
    rarity_counts: Counter[str],
    max_per_rarity: int,
    target_rarities: set[str] | None,
    seed: int = 0,
) -> list[tuple[str, str, list[str]]]:
    """Orders cards to fill the most starved rarities first, preferring single-rarity cards (cleanest labels)
    and interleaving rarities round-robin so every rare class gets balanced coverage."""
    rng = random.Random(seed)
    by_rar: dict[str, list[tuple[int, float, tuple[str, str, list[str]]]]] = {}
    for card in candidates:
        _, _, rlist = card
        wanted = [
            r for r in rlist
            if r in TRACKED_RARITIES
            and (target_rarities is None or r in target_rarities)
            and (max_per_rarity <= 0 or rarity_counts[r] < max_per_rarity)
        ]
        if not wanted:
            continue
        # Assign card to its rarest needed rarity; single-rarity cards sort first (tier 0 vs 1).
        r = min(wanted, key=lambda x: rarity_counts[x])
        tier = 0 if len(rlist) == 1 else 1
        by_rar.setdefault(r, []).append((tier, rng.random(), card))

    for r in by_rar:
        by_rar[r].sort(key=lambda x: (x[0], x[1]))

    # Round-robin starting from the rarest classes (fewest photos first)
    order = sorted(by_rar.keys(), key=lambda r: rarity_counts[r])
    seen: set[str] = set()
    out: list[tuple[str, str, list[str]]] = []
    pos = {r: 0 for r in order}
    while True:
        added = False
        for r in order:
            bucket = by_rar[r]
            while pos[r] < len(bucket) and bucket[pos[r]][2][0] in seen:
                pos[r] += 1
            if pos[r] < len(bucket):
                card = bucket[pos[r]][2]
                pos[r] += 1
                seen.add(card[0])
                out.append(card)
                added = True
        if not added:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="copy of Iris's data folder (iris.db)")
    ap.add_argument("--per-label", type=int, default=6, help="most photos kept per number and rarity")
    ap.add_argument("--workers", type=int, default=8, help="eBay searches at once")
    ap.add_argument("--limit", type=int, default=2000, help="most eBay searches this run")
    ap.add_argument("--all-sets", action="store_true", help="search entire catalog, prioritising rare/starved rarities")
    ap.add_argument("--max-per-rarity", type=int, default=0, help="stop adding photos for a rarity once it reaches this count (0 = unlimited)")
    ap.add_argument("--rarities", type=str, default="", help="optional comma-separated list of target rarities (e.g. GUR,GScR,HGR,GR,StR)")
    ap.add_argument("--extra-images", type=int, default=1, help="extra additionalImages to keep per listing for rare classes (<200 photos)")
    args = ap.parse_args()

    data = args.data.expanduser()
    out = data / "ebay"
    out.mkdir(exist_ok=True)
    labels_path, searched_path = out / "labels.json", out / "searched.json"
    labels: dict[str, dict] = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    searched: set[str] = set(json.loads(searched_path.read_text())) if searched_path.exists() else set()
    ebay = Ebay.from_env()
    if ebay is None:
        sys.exit("Set EBAY_APP_ID and EBAY_CERT_ID.")
    http = httpx.Client(timeout=30, follow_redirects=True, limits=httpx.Limits(max_connections=64))

    rarity_counts: Counter[str] = Counter(v["rarity"] for v in labels.values())
    target_rarities = {r.strip() for r in args.rarities.split(",") if r.strip()} or None

    all_cands = [c for c in cards(sqlite3.connect(data / "iris.db"), all_sets=args.all_sets) if c[0] not in searched]
    if args.all_sets or args.max_per_rarity > 0 or target_rarities:
        todo = prioritize(all_cands, rarity_counts, args.max_per_rarity, target_rarities)[: args.limit]
    else:
        todo = all_cands[: args.limit]

    print(f"{len(todo)} cards to search (from {len(all_cands)} unsearched), {args.workers} at a time", flush=True)
    lock = threading.Lock()

    def fetch(name: str, url: str) -> None:
        try:
            resp = http.get(big(url))
            resp.raise_for_status()
            (out / name).write_bytes(resp.content)
        except httpx.HTTPError:
            with lock:
                removed = labels.pop(name, None)
                if removed:
                    rarity_counts[removed["rarity"]] -= 1

    def one(card: tuple[str, str, list[str]]) -> None:
        number, title, rarities = card
        # Skip if all needed rarities on this card already hit max_per_rarity during this run
        if args.max_per_rarity > 0:
            with lock:
                if all(rarity_counts[r] >= args.max_per_rarity for r in rarities if target_rarities is None or r in target_rarities):
                    return
        try:
            listings = ebay.search(number)
        except httpx.HTTPError as e:
            print("search failed:", number, e, flush=True)
            return
        kept: Counter[str] = Counter()
        for item in listings:
            label = label_of(item, number, rarities)
            if label is None:
                continue
            rarity, edition = label
            if target_rarities and rarity not in target_rarities:
                continue
            urls: list[str] = []
            main_url = (item.get("image") or {}).get("imageUrl")
            if main_url:
                urls.append(main_url)
            with lock:
                rare_now = rarity_counts[rarity] < 200
            if args.extra_images > 0 and rare_now:
                for extra in (item.get("additionalImages") or [])[: args.extra_images]:
                    if u := extra.get("imageUrl"):
                        urls.append(u)
            item_id = item.get("itemId", "").replace("|", "_")
            for idx, url in enumerate(urls):
                suffix = "" if idx == 0 else f"_a{idx}"
                name = f"{squash(number)}-{item_id}{suffix}.jpg"
                with lock:
                    if name in labels or kept[rarity] >= args.per_label:
                        continue
                    if args.max_per_rarity > 0 and rarity_counts[rarity] >= args.max_per_rarity:
                        continue
                    kept[rarity] += 1
                    rarity_counts[rarity] += 1
                    labels[name] = {
                        "number": number, "title": title, "rarity": rarity, "edition": edition,
                        "listing": item.get("title", ""),
                    }
                downloads.submit(fetch, name, url)
        with lock:
            searched.add(number)

    def save() -> None:
        with lock:
            snapshot, done = dict(labels), sorted(searched)
        labels_path.write_text(json.dumps(snapshot, indent=0))
        searched_path.write_text(json.dumps(done))

    with ThreadPoolExecutor(args.workers * 4) as downloads, ThreadPoolExecutor(args.workers) as searches:
        for i, _ in enumerate(searches.map(one, todo)):
            if i % 100 == 99:
                save()
                print(f"{i + 1}/{len(todo)} searched, {len(labels)} photos", flush=True)
    save()
    print(f"{len(todo)} searched, {len(labels)} total photos", flush=True)
    print("Rarity counts:", rarity_counts.most_common(), flush=True)


if __name__ == "__main__":
    main()
