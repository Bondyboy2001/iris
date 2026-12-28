"""Rarity codes as Yugipedia writes them, with names and ordering."""

# Rarities below Super Rare, left out of sets and counts unless the viewer turns them on.
PLAIN = frozenset({
    "C", "R", "SP", "SSP", "NR", "NPR", "MLR",
    "DNPR", "DNRPR", "RPR", "DRPR", "KCC", "KCR",
})


def is_plain(codes) -> bool:
    """True when a card is printed only in PLAIN rarities (empty list is not plain)."""
    return bool(codes) and PLAIN.issuperset(codes)


_RARITIES: dict[str, tuple[str, str | None]] = {
    "C": ("Common", "No foil anywhere: plain name, plain artwork"),
    "KCC": ("Kaiba corporation common", "Japanese only: a common with a hi-tech pattern and \"KC\" logo foil over the whole card"),
    "SP": ("Short print", "Looks like a common; it was just printed in smaller numbers"),
    "SSP": ("Super short print", "Looks like a common; printed in even smaller numbers than a short print"),
    "R": ("Rare", "Silver foil name, plain artwork"),
    "KCR": ("Kaiba corporation rare", "Japanese only: silver foil name, with a hi-tech pattern and \"KC\" logo foil over the whole card"),
    "NR": ("Normal rare", None),
    "MLR": ("Millennium rare", None),
    "NPR": ("Normal parallel rare", "A faint foil sheen over the whole card, plain name"),
    "DNPR": ("Duel terminal normal parallel rare", None),
    "DNRPR": ("Duel terminal normal rare parallel rare", None),
    "RPR": ("Rare parallel rare", None),
    "DRPR": ("Duel terminal rare parallel rare", None),
    "MSR": ("Mosaic rare", "Foil over the whole card in a pattern of tiny squares"),
    "SFR": ("Starfoil rare", "Foil over the whole card in a pattern of little stars"),
    "ShR": ("Shatterfoil rare", "Foil over the whole card in a shattered-glass pattern"),
    "SR": ("Super rare", "Shiny holo artwork, plain name"),
    "MLSR": ("Millennium super rare", None),
    "SPR": ("Super parallel rare", "Shiny holo artwork, with a faint parallel sheen over the whole card"),
    "UR": ("Ultra rare", "Gold foil name and shiny holo artwork"),
    "MLUR": ("Millennium ultra rare", None),
    "UPR": ("Ultra parallel rare", "Gold foil name and holo artwork, with a faint parallel sheen over the whole card"),
    "PlR": ("Platinum rare", "Silver name, silver foil frame edges and silver shine on the artwork"),
    "GUR": ("Gold rare", "Gold name, gold foil frame edges and gold shine on the artwork"),
    "MLGR": ("Millennium gold rare", None),
    "PGR": ("Premium gold rare", "Gold name and frame edges, glittery textured gold shine on the artwork"),
    "ScR": ("Secret rare", "Rainbow name, sparkly diagonal pattern on the artwork"),
    "MLScR": ("Millennium secret rare", None),
    "GScR": ("Gold secret rare", "Gold name, gold glitter on the artwork"),
    "EScR": ("Extra secret rare", "Rainbow name, secret rare artwork and a holo sheen across the whole card"),
    "UScR": ("Ultra secret rare", None),
    "20ScR": ("20th secret rare", None),
    "PlScR": ("Platinum secret rare", "Silver name, silver glitter on the artwork"),
    "ScPR": ("Secret parallel rare", None),
    "EScPR": ("Extra secret parallel rare", None),
    "PScR": ("Prismatic secret rare", "Rainbow name, a fine criss-cross prism pattern on the artwork"),
    "UtR": ("Ultimate rare", "Raised, textured artwork, frame and level stars; feel it with a finger"),
    "CR": ("Collector's rare", "Starlight-style rainbow streaks on the name and artwork only"),
    "QCScR": ("Quarter century secret rare", '"25th" watermark across the text box'),
    "GR": ("Ghost rare", "Pale, silvery 3D hologram in place of the artwork"),
    "HGR": ("Holographic rare", "Like a ghost rare, but the 3D hologram artwork is in full colour; mostly Japanese sets"),
    "StR": ("Starlight rare", "Rainbow foil streaks across the whole card, not only the artwork"),
    "10000ScR": ("10000 secret rare", "Only Ten Thousand Dragon: secret rare foil with a unique pattern"),
}

_BY_CODE = {c.lower(): c for c in _RARITIES}
_BY_NAME = {name.lower(): c for c, (name, _) in _RARITIES.items()}
_RANK = {c: i for i, c in enumerate(_RARITIES)}


def by_rank(codes: list[str]) -> list[str]:
    """Codes sorted commoner first; unknown codes last."""
    return sorted(codes, key=lambda c: _RANK.get(c, len(_RANK)))


def rarity_code(raw: str) -> str:
    s = " ".join(raw.split())
    key = s.lower()
    return _BY_CODE.get(key) or _BY_NAME.get(key) or s


def rarity_name(code: str) -> str:
    if code in _RARITIES:
        return _RARITIES[code][0]
    return code[:1] + code[1:].lower() if " " in code else code
