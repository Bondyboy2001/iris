"""Edition and card-rarity metadata lookups backed by Store."""

from app.numbers import has_editions
from app.store import Store

EDITIONS = ["unlimited", "first"]
UNKNOWN, UNMARKED = "unknown", "unmarked"


class Catalog:
    def __init__(self, store: Store, wiki=None):
        self.store = store
        self.wiki = wiki

    def editions(self, lst: dict, owned: list[str] | None = None) -> dict:
        """Whether a set has separate 1st Edition and Unlimited collections, and its default edition."""
        printings = lst.get("printings")
        if printings in (None, UNKNOWN, UNMARKED):
            printed = EDITIONS if has_editions(lst["language"]) else []
        else:
            printed = [e for e in printings.split(",") if e]
        owned = self.store.editions_in(lst["id"]) if owned is None else owned
        eds = [e for e in EDITIONS if e in printed or e in owned]
        return {
            "has_editions": len(eds) > 1,
            "edition_marked": bool(eds),
            "default_edition": eds[0] if len(eds) == 1 else "unlimited",
        }

    def describe(self, number: str) -> tuple[int, bool]:
        """Returns (max rarity count across matching sets, whether any matching set has two editions)."""
        found = [
            (lst, card)
            for lst in self.store.lists_by_code(number.partition("-")[0])
            if (card := self.store.find_card(lst["id"], number))
        ]
        return (
            max((len(card["rarities"]) for _, card in found), default=0),
            any(self.editions(lst)["has_editions"] for lst, _ in found),
        )
