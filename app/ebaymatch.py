"""Telling eBay listings apart: whether a listing's title is one raw copy of a card, and of which rarity and edition.
Used to price a duplicate from what's for sale (app/ebaysell.py) and by the photo-collecting tools."""

import re

from app.rarities import rarity_name

# Listings that aren't one real copy of the card.
_NOT_ONE_COPY = re.compile(r"\b(lot|bundle|playset|proxy|orica|custom|fan ?made|replica|x[2-9]|[2-9]x|choose|pick)\b", re.I)
# Graded copies in a slab, which sell for many times a raw card.
# Grading companies, by name or with a grade ("PSA10"); ARS and TAG are words too, so only with one.
_GRADER = r"psa|cgc|bgs|beckett|cga|pca|pgs|sgc"
_GRADED = re.compile(rf"\b({_GRADER}|ars|tag|ags)\s?\d|\b({_GRADER}|graded|grading|gem ?mint|slab(bed)?)\b"
                     r"|\bmint\s?(9\.5|10)\b", re.I)
FIRST_EDITION = re.compile(r"\b(1st|first ed)", re.I)


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _words(text: str) -> str:
    """Lowercase words between single spaces, apostrophes dropped ("Collector's" is "collectors")."""
    return " " + re.sub(r"[^a-z0-9]+", " ", re.sub(r"['’]", "", text.lower())).strip() + " "


def is_rarity(title: str, rarity: str, rarities: list[str]) -> bool:
    """The title names this rarity, and not just as part of a longer one the card also comes in ("Secret rare" inside
    "Prismatic secret rare")."""
    words = _words(title)
    names = {r: _words(rarity_name(r)) for r in rarities}

    def says(r):
        return names[r] in words or f" {r.lower()} " in words

    return says(rarity) and not any(r != rarity and names[rarity] in names[r] and says(r) for r in rarities)


def is_one_copy(title: str, number: str) -> bool:
    """The listing's title names the number and is one raw copy of it: not a lot, a proxy or a graded slab."""
    return squash(number) in squash(title) and not _NOT_ONE_COPY.search(title) and not _GRADED.search(title)
