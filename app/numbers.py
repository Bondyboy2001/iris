"""Card numbers as printed on cards, and the languages their regions belong to."""

import re
from dataclasses import dataclass
from functools import lru_cache

# Two-letter regions first, so "JP" wins over single-letter codes.
_REGIONS2 = ["JP", "EN", "KR", "AE", "FR", "DE", "IT", "PT", "SP", "SC", "TC", "NA", "EU", "AU", "JA"]
_REGIONS1 = ["E", "G", "F", "I", "S", "P", "K"]
REGIONS = _REGIONS2 + _REGIONS1
_REGION_RE = "|".join(REGIONS)

_REGION_LANGUAGE = {
    "JP": "ja", "JA": "ja",
    "EN": "en", "NA": "en", "EU": "en", "AU": "en", "E": "en",
    "AE": "ae",
    "KR": "ko", "K": "ko",
    "FR": "fr", "F": "fr", "FC": "fr",
    "DE": "de", "G": "de",
    "IT": "it", "I": "it",
    "PT": "pt", "P": "pt",
    "SP": "es", "S": "es",
    "SC": "zh-hans",
    "TC": "zh-hant",
}

# Languages printed without 1st Edition and Unlimited runs.
NO_EDITIONS = frozenset({"ja", "zh-hans", "zh-hant"})


def has_editions(language: str) -> bool:
    return language not in NO_EDITIONS


# Numbers are digits, sometimes after a letter (token T23), two letters + digit(s) (promos like EEN-ENSE2), or TKN.
_SUFFIX = re.compile(rf"^({_REGION_RE})?([A-Z]?\d{{2,3}}|[A-Z]{{2}}\d{{1,2}}|TKN)$")
# Without a dash, an all-digit number is tried first so "LOB001" isn't split as "LO" + "B001".
_NO_DASH = [
    re.compile(rf"^([A-Z0-9]{{2,5}}?)({_REGION_RE})?(\d{{2,3}})$"),
    re.compile(rf"^([A-Z0-9]{{2,5}}?)({_REGION_RE})?([A-Z]\d{{2,3}})$"),
]
_SET = re.compile(r"^[A-Z0-9]{2,6}$")


@dataclass(frozen=True)
class CardNumber:
    set_code: str
    region: str | None
    num: str

    @property
    def text(self) -> str:
        return f"{self.set_code}-{self.region or ''}{self.num}"


def _tidy(raw: str) -> str:
    return re.sub(r"\s+", "", raw).upper()


def parse_number(raw: str) -> CardNumber | None:
    s = _tidy(raw)
    if "-" in s:
        set_code, _, rest = s.partition("-")
        m = _SUFFIX.match(rest)
        if not _SET.match(set_code) or not m:
            return None
        return CardNumber(set_code, m.group(1), m.group(2))
    for pattern in _NO_DASH:
        m = pattern.match(s)
        if m and re.search(r"[A-Z]", m.group(1)):
            return CardNumber(m.group(1), m.group(2), m.group(3))
    return None


def region_language(region: str) -> str | None:
    return _REGION_LANGUAGE.get(region.upper())


_LOCAL_PARTS_RE = re.compile(r"([A-Z]{0,2})(\d+)")
_MATCHING_REGIONS: dict[str, tuple[str, ...]] = {
    reg: tuple(r for r in REGIONS if r == reg or _REGION_LANGUAGE.get(r) == _REGION_LANGUAGE.get(reg))
    for reg in ("", *REGIONS, *_REGION_LANGUAGE)
}


@lru_cache(maxsize=16384)
def local_parts(number: str, region: str) -> tuple[str, str] | None:
    """A card number's part after the set code and region, split into (letters, digits).
    Matches same-language region prefixes too (e.g. Korean LOB is 'LOB-K125' in a KR set)."""
    rest = number.split("-", 1)[-1]
    candidates = _MATCHING_REGIONS.get(region)
    if candidates is None:
        lang = region_language(region)
        candidates = tuple(r for r in REGIONS if r == region or _REGION_LANGUAGE.get(r) == lang)
    for r in candidates:
        if rest.startswith(r):
            rest = rest[len(r):]
            break
    m = _LOCAL_PARTS_RE.fullmatch(rest)
    return (m.group(1), m.group(2)) if m else None


@lru_cache(maxsize=16384)
def printed_code(number: str, region: str) -> str:
    """The set code as printed on a card before its number (e.g. 'FOTB-KR', 'LOB-K')."""
    short = printed_number(number, region)
    return number[: len(number) - len(short)].rstrip("-") if number.endswith(short) else number.split("-")[0]


def printed_number(number: str, region: str) -> str:
    """The number printed after the set code and region (e.g. 'T01' for 'QCDB-JPT01' in a JP set)."""
    parts = local_parts(number, region)
    return "".join(parts) if parts else number.split("-")[-1]
