"""SQLite schema, migrations, and read queries used by evaluation and benchmark tooling."""

import hashlib
import json
import re
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

from app.rarities import PLAIN, by_rank, is_plain, rarity_code

_PLAIN_SQL = ", ".join(f"'{r}'" for r in sorted(PLAIN))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lists (
    id INTEGER PRIMARY KEY, set_code TEXT NOT NULL, region TEXT NOT NULL, language TEXT NOT NULL,
    set_name TEXT NOT NULL, page_title TEXT NOT NULL UNIQUE, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cards (
    list_id INTEGER NOT NULL REFERENCES lists(id), number TEXT NOT NULL, position INTEGER NOT NULL,
    name TEXT NOT NULL, card_title TEXT NOT NULL, rarities TEXT NOT NULL, PRIMARY KEY (list_id, number));
CREATE TABLE IF NOT EXISTS card_info (
    card_title TEXT PRIMARY KEY, local_names TEXT NOT NULL, image_base TEXT, name TEXT, printings TEXT);
CREATE TABLE IF NOT EXISTS image_index (card_title TEXT PRIMARY KEY, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS card_images (
    card_title TEXT NOT NULL, filename TEXT NOT NULL, url TEXT NOT NULL, position INTEGER NOT NULL,
    PRIMARY KEY (card_title, filename));
CREATE INDEX IF NOT EXISTS card_images_filename ON card_images(filename);
CREATE INDEX IF NOT EXISTS cards_title ON cards(card_title);
CREATE INDEX IF NOT EXISTS cards_key ON cards(UPPER(REPLACE(number, '-', '')));
CREATE INDEX IF NOT EXISTS cards_tail ON cards(UPPER(SUBSTR(number, INSTR(number, '-') + 1)));
CREATE INDEX IF NOT EXISTS cards_order ON cards(list_id, position);
CREATE INDEX IF NOT EXISTS card_images_order ON card_images(card_title, position, filename, url);
CREATE INDEX IF NOT EXISTS lists_code_language ON lists(set_code, language);
CREATE TABLE IF NOT EXISTS copies (
    id INTEGER PRIMARY KEY AUTOINCREMENT, list_id INTEGER NOT NULL, number TEXT NOT NULL,
    rarity TEXT NOT NULL, added_at TEXT NOT NULL, edition TEXT NOT NULL DEFAULT 'unlimited',
    front_photo TEXT, back_photo TEXT);
CREATE INDEX IF NOT EXISTS copies_card ON copies(list_id, number);
CREATE TABLE IF NOT EXISTS collections (
    list_id INTEGER NOT NULL, edition TEXT NOT NULL, PRIMARY KEY (list_id, edition));
CREATE TABLE IF NOT EXISTS galleries_read (list_id INTEGER PRIMARY KEY REFERENCES lists(id), fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS set_codes (code TEXT PRIMARY KEY, set_names TEXT NOT NULL);
DROP TABLE IF EXISTS set_code_english;
DROP TABLE IF EXISTS prices;
CREATE TABLE IF NOT EXISTS set_code_na (code TEXT PRIMARY KEY, has_na INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS set_covers (
    list_id INTEGER PRIMARY KEY REFERENCES lists(id), filename TEXT, url TEXT, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ebay_listings (
    copy_id INTEGER PRIMARY KEY, sku TEXT NOT NULL, status TEXT NOT NULL, price REAL, currency TEXT,
    offer_id TEXT, listing_id TEXT, images TEXT, error TEXT, auto INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS list_totals (list_id INTEGER PRIMARY KEY, total INTEGER NOT NULL,
                                        total_shiny INTEGER NOT NULL);
"""

_CARD_COLUMNS = """c.list_id, c.number, c.position, c.label, c.name, c.card_title, c.rarities,
                   i.local_names, i.image_base, i.name AS printed_name,
                   i.printings IS NOT NULL AS has_printings"""
_CARD_SELECT = f"SELECT {_CARD_COLUMNS} FROM cards c LEFT JOIN card_info i ON i.card_title = c.card_title"
_LISTED_SQL = """SELECT DISTINCT c.list_id, c.number, COALESCE(j.value, 'Unknown') AS rarity
                 FROM cards c LEFT JOIN json_each(c.rarities) j"""


def _artwork_tag(card_title: str) -> str | None:
    m = re.search(r"\(([^()]*)\)$", card_title)
    if not m or m.group(1) == "card":
        return None
    return re.sub(r"[^A-Za-z0-9]", "", m.group(1)) or None


def _card(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    d["name"] = d.pop("printed_name", None) or d["name"]
    d["rarities"] = by_rank(json.loads(d["rarities"]))
    d["plain"] = is_plain(d["rarities"])
    d["has_info"] = d["local_names"] is not None and bool(d.pop("has_printings"))
    d["local_names"] = json.loads(d["local_names"]) if d["local_names"] else {}
    return d


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.lists_saved = 0
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.execute("PRAGMA mmap_size=268435456")
            self._db.execute("PRAGMA temp_store=MEMORY")
            self._migrate()

    def _migrate(self) -> None:
        self._db.executescript(_SCHEMA)
        if self._db.execute("PRAGMA user_version").fetchone()[0] < 1:
            tagged = [r[0] for r in self._db.execute("SELECT card_title FROM image_index") if _artwork_tag(r[0])]
            self._db.executemany("DELETE FROM card_images WHERE card_title = ?", [(t,) for t in tagged])
            self._db.executemany("DELETE FROM image_index WHERE card_title = ?", [(t,) for t in tagged])
            self._db.execute("PRAGMA user_version = 1")
        if not self._has_column("lists", "printings"):
            self._db.execute("ALTER TABLE lists ADD COLUMN printings TEXT")
        if not self._has_column("copies", "edition"):
            self._db.execute("ALTER TABLE copies ADD COLUMN edition TEXT NOT NULL DEFAULT 'unlimited'")
        for col in (
            "front_photo", "back_photo", "guessed_rarity", "guessed_edition", "guessed_number",
            "photo_read", "photo_read_at", "photo_read_number", "photo_read_edition",
            "condition", "guessed_condition", "grade_info",
        ):
            if not self._has_column("copies", col):
                self._db.execute(f"ALTER TABLE copies ADD COLUMN {col} TEXT")
        if not self._has_column("copies", "read_checked"):
            self._db.execute("ALTER TABLE copies ADD COLUMN read_checked INTEGER NOT NULL DEFAULT 0")
        if not self._has_column("card_info", "name"):
            self._db.execute("ALTER TABLE card_info ADD COLUMN name TEXT")
            self._db.execute("DELETE FROM card_info WHERE card_title LIKE '%(%'")
        if not self._has_column("card_info", "printings"):
            self._db.execute("ALTER TABLE card_info ADD COLUMN printings TEXT")
        if self._db.execute("PRAGMA user_version").fetchone()[0] < 2:
            self._db.execute("""UPDATE card_info SET printings = NULL WHERE printings IS NOT NULL
                                AND EXISTS (SELECT 1 FROM json_each(printings) WHERE type = 'array')""")
            self._db.execute("PRAGMA user_version = 2")
        if self._db.execute("PRAGMA user_version").fetchone()[0] < 3:
            self._db.execute("INSERT OR IGNORE INTO collections SELECT DISTINCT list_id, edition FROM copies")
            self._db.execute("PRAGMA user_version = 3")
        if self._db.execute("PRAGMA user_version").fetchone()[0] < 5:
            self._recode_rarities()
            self._db.execute("PRAGMA user_version = 5")
        if not self._has_column("cards", "label"):
            self._db.execute("ALTER TABLE cards ADD COLUMN label TEXT NOT NULL DEFAULT ''")
            custom = self._db.execute(
                "SELECT c.list_id, c.number FROM cards c JOIN lists l ON l.id = c.list_id WHERE l.set_code = 'CUSTOM'"
            ).fetchall()
            numbers = {(r[0], r[1]) for r in custom}
            for list_id, number in custom:
                base = re.sub(r"-\d+$", "", number)
                label = "" if number.startswith("#") else base if (list_id, base) in numbers else number
                self._db.execute("UPDATE cards SET label = ? WHERE list_id = ? AND number = ?", (label, list_id, number))
        rules = hashlib.sha1(f"{_LISTED_SQL}|{_PLAIN_SQL}".encode()).hexdigest()
        row = self._db.execute("SELECT value FROM meta WHERE key = 'list_totals_rules'").fetchone()
        if row is None or row[0] != rules:
            self._db.execute("DELETE FROM list_totals")
            self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('list_totals_rules', ?)", (rules,))
        self._db.execute("CREATE INDEX IF NOT EXISTS copies_collection ON copies(list_id, edition, number, rarity)")
        stats = self._db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_stat1'").fetchone()
        if not stats or not self._db.execute("SELECT 1 FROM sqlite_stat1 WHERE idx = 'copies_collection'").fetchone():
            self._db.execute("ANALYZE copies")

    def _has_column(self, table: str, column: str) -> bool:
        return column in {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}

    def _recode_rarities(self) -> None:
        db = self._db
        cards = []
        for lid, num, raw in db.execute("SELECT list_id, number, rarities FROM cards"):
            old = json.loads(raw)
            if (new := [rarity_code(r) for r in old]) != old:
                cards.append((json.dumps(new), lid, num))
        copies = [(new, old) for (old,) in db.execute("SELECT DISTINCT rarity FROM copies")
                  if (new := rarity_code(old)) != old]
        if cards or copies:
            db.execute("BEGIN")
            db.executemany("UPDATE cards SET rarities = ? WHERE list_id = ? AND number = ?", cards)
            db.executemany("UPDATE copies SET rarity = ? WHERE rarity = ?", copies)
            db.execute("DELETE FROM list_totals")
            db.execute("COMMIT")

    def _all(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def lists_by_code(self, set_code: str) -> list[dict]:
        return [dict(r) for r in self._all("SELECT * FROM lists WHERE set_code = ? ORDER BY id", set_code)]

    def find_card(self, list_id: int, number: str) -> dict | None:
        return _card(self._one(f"{_CARD_SELECT} WHERE c.list_id = ? AND c.number = ?", list_id, number))

    def card_numbers(self) -> list[str]:
        """Every known card number (custom cards aside), for matching photo reads."""
        with self._lock:
            cur = self._db.cursor()
            cur.row_factory = None
            blob = cur.execute(
                "SELECT group_concat(number, '\n') FROM cards "
                "WHERE list_id NOT IN (SELECT id FROM lists WHERE set_code = 'CUSTOM')"
            ).fetchone()[0]
        return list(dict.fromkeys(blob.splitlines())) if blob else []

    def owned_set_codes(self) -> set[str]:
        return {r["set_code"] for r in self._all(
            "SELECT DISTINCT l.set_code FROM copies c JOIN lists l ON l.id = c.list_id")}

    def title_of(self, number: str) -> str | None:
        row = self._one("SELECT card_title FROM cards WHERE UPPER(REPLACE(number, '-', '')) = ? LIMIT 1",
                        number.upper().replace("-", ""))
        return row["card_title"] if row else None

    def numbers_for_titles(self, titles: Iterable[str]) -> list[str]:
        ordered = list(dict.fromkeys(titles))
        if not ordered:
            return []
        marks = ",".join("?" * len(ordered))
        rows = self._all(
            f"SELECT c.card_title, c.number FROM cards c JOIN lists l ON l.id = c.list_id "
            f"WHERE l.set_code != 'CUSTOM' AND c.card_title IN ({marks})",
            *ordered,
        )
        by_title: dict[str, list[str]] = {}
        for r in rows:
            by_title.setdefault(r["card_title"], []).append(r["number"])
        out: list[str] = []
        for t in ordered:
            out.extend(by_title.get(t, ()))
        return list(dict.fromkeys(out))

    def editions_in(self, list_id: int) -> list[str]:
        return [r["edition"] for r in self._all(
            "SELECT edition FROM collections WHERE list_id = ? ORDER BY edition = 'first'", list_id)]

    def all_copies(self) -> list[sqlite3.Row]:
        return self._all("SELECT id, list_id, edition, number, rarity, front_photo, back_photo, added_at FROM copies ORDER BY id")
