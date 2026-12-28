"""Reads the number printed on a photo of a card, such as PTDN-KR016, and matches it to a number Iris knows.

The card is straightened first (cardcrop), so its number sits in a known band just under the artwork, on the right.
Thin strips across that band are read on their own, which copes with the faint print far better than finding text on
the whole photo. When the card's outline can't be made out (often a sleeved card), the strips are read off the rough
box round it, and only when they name no card surely is text looked for around it, which is far slower and less sure. Each read is then matched to the nearest known number, forgiving the
characters OCR mixes up (T and I, O and 0), and the reads vote.
"""

import functools
import os
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import numpy as np
from PIL import Image

from app.artmatch import ROTATE_THRESHOLD
from app.cardcrop import best_view, card_or_area, finds, ml_session, strips

# The number's band on a straightened card (cardcrop's margin included), as fractions of its width and height.
STRIP_LEFT, STRIP_RIGHT = 0.5, 0.95
STRIP_TOPS = tuple(round(0.655 + 0.01 * i, 3) for i in range(10))
STRIP_HEIGHT = 0.04
# Pendulum monsters print their set number on the bottom-left, left of ATK/DEF and above the passcode: at about 0.86 on a
# straightened card, and lower on the rough box round a sleeved one, which the later strips are for.
PENDULUM_LEFT, PENDULUM_RIGHT = 0.05, 0.45
PENDULUM_TOPS = (0.855, 0.865, 0.875, 0.885, 0.900, 0.915)
# The strips the number is nearly always in, read first: on a straightened card it sits a little higher than on the
# rough box round one. The rest are only read when these don't name a card surely.
FIRST_STRIPS = {"card": (3, 4, 5, 6), "rough": (6, 7, 8, 9)}
# Without an outline: the area round the card is scaled to AREA_SIDE on its long side (the number is tiny), and text is
# looked for in the band of it the number is in (AREA_BAND, top to bottom), on a copy no bigger than FIND_SIDE, which is
# far quicker; the lines found are read from the full size.
AREA_SIDE = 2000
AREA_BAND = (0.45, 0.9)
FIND_SIDE = 1280
# Width over height of a line found that could be the number (about 5); rules text runs far longer.
LINE_RATIO = (2.5, 10)
# Lines read less surely than this are dropped, as RapidOCR's own pipeline does.
MIN_SCORE = 0.5
# onnxruntime threads: few, and sleeping while they wait rather than spinning. The NAS is busy with other work, and
# spinning threads fighting it made reads about three times slower.
OCR_THREADS = 2
# A read matches a known number when they differ by at most this: a look-alike swap costs LOOKALIKE, anything else 1.
MAX_COST = 1.5
LOOKALIKE = 0.3
# A match by look-alike swaps alone (up to three), with no character really different.
SURE_COST = 3 * LOOKALIKE
LOOKALIKES = ("0ODQU", "1ILTJ", "2Z", "5S", "6G", "8B", "RPK", "MN", "VY", "4A")
# Seconds a read waits for a stale index of known numbers to be made again before using the old one.
INDEX_WAIT = 1.0

_PATTERN = re.compile(r"[A-Z0-9]{2,5}-[A-Z0-9]{2,6}")
_SAME = str.maketrans({c: group[0] for group in LOOKALIKES for c in group})
_CLOSE = frozenset((a, b) for group in LOOKALIKES for a in group for b in group if a != b)

class Ocr(Protocol):
    def read_lines(self, lines: list[np.ndarray]) -> list[tuple[str, float]]:
        """Each RGB image read as one line of text: (text, confidence) for each."""

    def find_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        """The lines of text found anywhere on an RGB image, read."""


def _skeleton(s: str) -> str:
    return s.translate(_SAME)


def _cost(a: str, b: str) -> float:
    """Edit distance where swapping look-alike characters is cheap; anything over MAX_COST comes back bigger."""
    if a == b:
        return 0.0
    if abs(len(a) - len(b)) > MAX_COST:
        return MAX_COST + 1
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            swap = 0.0 if ca == cb else LOOKALIKE if (ca, cb) in _CLOSE else 1.0
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + swap))
        if min(cur) > MAX_COST:
            return MAX_COST + 1
        prev = cur
    return prev[-1]


class NumberIndex:
    """Known card numbers, split at the dash into set code and the rest, for matching reads."""

    def __init__(self, numbers: Iterable[str] | str):
        self._rests: dict[str, set[str]] = defaultdict(set)
        self._code_skels: dict[str, list[str]] | None = None
        self._rest_skels: dict[str, tuple[dict[str, list[str]], dict[str, list[str]]]] = {}
        blob = numbers if isinstance(numbers, str) else "\n".join(numbers)
        for number in blob.upper().splitlines():
            code, dash, rest = number.partition("-")
            if dash and rest:
                self._rests[code].add(rest)

    @property
    def rests(self) -> dict[str, set[str]]:
        return self._rests

    @staticmethod
    def _build_skels(known: Iterable[str]) -> dict[str, list[str]]:
        by_skel: dict[str, list[str]] = {}
        for k in known:
            by_skel.setdefault(_skeleton(k), []).append(k)
        return by_skel

    @staticmethod
    def _build_rest_index(known: Iterable[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Exact skeleton map plus 1-deletion skeleton map (SymSpell): every string within MAX_COST (<=1 real edit)
        shares either its skeleton or a 1-char deletion of its skeleton."""
        exact: dict[str, list[str]] = {}
        del1: dict[str, list[str]] = {}
        for k in known:
            sk = _skeleton(k)
            exact.setdefault(sk, []).append(k)
            seen_d: set[str] = set()
            for i in range(len(sk)):
                d = sk[:i] + sk[i + 1:]
                if d not in seen_d:
                    seen_d.add(d)
                    del1.setdefault(d, []).append(k)
        return exact, del1

    @staticmethod
    def _near_rest(read: str, exact: dict[str, list[str]], del1: dict[str, list[str]],
                   limit: float = MAX_COST) -> list[tuple[float, str]]:
        sk = _skeleton(read)
        pool = exact.get(sk)
        if pool is not None:
            return [(cost, k) for k in pool if (cost := _cost(read, k)) <= limit]
        if limit < 1.0:
            return []
        cands: set[str] = set()
        if hit := del1.get(sk):
            cands.update(hit)
        for i in range(len(sk)):
            d = sk[:i] + sk[i + 1:]
            if hit := exact.get(d):
                cands.update(hit)
            if hit := del1.get(d):
                cands.update(hit)
        return [(cost, k) for k in cands if (cost := _cost(read, k)) <= limit]

    def match(self, read: str, owned: Collection[str] = ()) -> list[tuple[float, str]]:
        """Known numbers near a read such as "PIDN-KRO16", cheapest first. A set code more than look-alikes away from
        the read's is only taken for a set in owned: with every set known, a read missing a letter ("02-KR027" for
        RC02-KR027) is near some other set's number (DP2-KR027), and the sets already collected are the likely ones."""
        if self._code_skels is None:
            self._code_skels = self._build_skels(self.rests)
        code, _, rest = read.partition("-")
        found = []
        # Without a matching skeleton, a set code needs at least one full-cost edit. Only owned sets can match.
        code_pool = self._code_skels.get(_skeleton(code))
        if code_pool is not None:
            near_codes = [(cost, k) for k in code_pool if (cost := _cost(code, k)) <= MAX_COST]
        else:
            clen = len(code)
            near_codes = [(cost, k) for k in {c for c in owned if c in self.rests and abs(len(c) - clen) <= 1}
                          if (cost := _cost(code, k)) <= MAX_COST]
        for code_cost, known_code in near_codes:
            if code_cost >= 1 and known_code not in owned:
                continue
            r_idx = self._rest_skels.get(known_code)
            if r_idx is None:
                r_idx = self._rest_skels[known_code] = self._build_rest_index(self.rests[known_code])
            budget = MAX_COST - code_cost + 1e-9
            for rest_cost, known_rest in self._near_rest(rest, r_idx[0], r_idx[1], budget):
                if code_cost + rest_cost <= MAX_COST:
                    found.append((code_cost + rest_cost, f"{known_code}-{known_rest}"))
        return sorted(found)


def best_number(reads: Iterable[tuple[str, float]], index: NumberIndex, owned: Collection[str] = (),
                max_cost: float = MAX_COST, matches: dict[str, list[tuple[float, str]]] | None = None,
                accept: Callable[[str], bool] | None = None) -> str | None:
    """The known number the reads point to most strongly: each read votes for its nearest numbers by its confidence,
    less for a poorer match. Reads further than max_cost from every number don't vote. matches keeps each raw read's
    matches, for calls on the same reads to share. accept, when given, says which numbers the photo could be (its
    artwork): a read votes for the nearest of those it's near, such as LDK2-ENT02 (a token) for the read LDK2-ENJ02,
    as T and J look alike; for its nearest of all when it's near none."""
    votes: dict[str, float] = defaultdict(float)
    matches = {} if matches is None else matches
    for text, confidence in reads:
        if text not in matches:
            matches[text] = index.match(text, owned)
        found = matches[text]
        if accept is not None:
            found = [m for m in found if accept(m[1])] or found
        if not found or found[0][0] > max_cost:
            continue
        cheapest = found[0][0]
        tied = [number for cost, number in found if cost == cheapest]
        for number in tied:
            votes[number] += confidence * (1 - cheapest / (2 * MAX_COST)) / len(tied)
    return max(votes, key=votes.get) if votes else None


def number_reads(texts: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
    """The parts of OCR text shaped like a card number. Every number has a digit, which rules out such as "YU-GI"."""
    reads = []
    for text, confidence in texts:
        tidy = re.sub(r"\s+", "", text.upper()).replace("—", "-").replace("–", "-")
        reads += [(read, confidence) for m in _PATTERN.finditer(tidy) if re.search(r"\d", read := m.group())]
    return reads


def _read_strips_oriented(card: Image.Image, ocr: Ocr, first: tuple[int, ...],
                          sure: Callable[[list[tuple[str, float]]], bool]) -> tuple[list[tuple[str, float]], bool]:
    flat = np.asarray(card)
    # Upright first; a card photographed upside down straightens upside down.
    for rotated, turned in ((False, flat), (True, flat[::-1, ::-1])):
        bands = strips(turned, STRIP_TOPS, STRIP_HEIGHT, STRIP_LEFT, STRIP_RIGHT)
        # The likeliest strips alone take under half the time, and are enough when they name a card surely.
        if (reads := number_reads(ocr.read_lines([bands[i] for i in first]))) and sure(reads):
            return reads, rotated
        reads += number_reads(ocr.read_lines([s for i, s in enumerate(bands) if i not in first]))
        if reads:
            return reads, rotated
    # Pendulum cards print their number at the bottom-left instead of under the artwork.
    for rotated, turned in ((False, flat), (True, flat[::-1, ::-1])):
        pbands = strips(turned, PENDULUM_TOPS, STRIP_HEIGHT, PENDULUM_LEFT, PENDULUM_RIGHT)
        if reads := number_reads(ocr.read_lines(pbands)):
            return reads, rotated
    return [], False


def _read_photo_oriented(img: Image.Image, ocr: Ocr,
                         sure: Callable[[list[tuple[str, float]]], bool] = lambda reads: False,
                         found: tuple | None = None) -> tuple[list[tuple[str, float]], bool]:
    card, area, rough = found or card_or_area(img)
    if card is not None:
        return _read_strips_oriented(card, ocr, FIRST_STRIPS["card"], sure)
    if rough is not None:
        reads, rotated = _read_strips_oriented(rough, ocr, FIRST_STRIPS["rough"], sure)
        # Without the area round the card (finds()'s last try), there's nowhere to look for text.
        if (reads and sure(reads)) or area is None:
            return reads, rotated
    top, bottom = AREA_BAND
    band = area.crop((0, round(area.height * top), area.width, round(area.height * bottom)))
    scale = AREA_SIDE / max(area.size)
    band = band.resize((round(band.width * scale), round(band.height * scale)), Image.Resampling.BICUBIC)
    return number_reads(ocr.find_text(np.asarray(band))), False


def read_photo(img: Image.Image, ocr: Ocr,
               sure: Callable[[list[tuple[str, float]]], bool] = lambda reads: False,
               found: tuple | None = None) -> list[tuple[str, float]]:
    """Everything shaped like a card number found on a photo of one card, with OCR's confidence in each.

    Without an outline, the strips are first read off the rough card, and kept when sure() says they name a card:
    that takes a second on the NAS, where looking for text round the card takes about eight. found is card_or_area's
    answer for the photo, when it's already known."""
    return _read_photo_oriented(img, ocr, sure, found)[0]


@functools.cache
def _calm_onnxruntime() -> None:
    """Makes RapidOCR's onnxruntime sessions sleep while waiting for work, which its settings can't ask for."""
    from rapidocr.inference_engine.onnxruntime import main as ort_engine

    session = ort_engine.OrtInferSession
    make_options = session._init_sess_opts

    def calm_options(cfg):
        options = make_options(cfg)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return options

    session._init_sess_opts = staticmethod(calm_options)


def _ocr_threads() -> int:
    try:
        threads = int(os.environ.get("IRIS_OCR_THREADS", str(OCR_THREADS)))
    except ValueError:
        return OCR_THREADS
    return threads if 1 <= threads <= (os.cpu_count() or OCR_THREADS) else OCR_THREADS


class RapidOcr:
    """RapidOCR (PaddleOCR's models on onnxruntime). Calls take turns, as the engine isn't safe to share."""

    def __init__(self, korean: bool = False):
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        _calm_onnxruntime()
        params = {"Global.log_level": "error", "Det.limit_type": "max", "Det.limit_side_len": FIND_SIDE,
                  "Rec.rec_batch_num": len(STRIP_TOPS),
                  "EngineConfig.onnxruntime.intra_op_num_threads": _ocr_threads()}
        if korean:  # the default model reads Latin, Chinese and Japanese, but not Hangul
            params |= {"Rec.lang_type": LangRec.KOREAN, "Rec.ocr_version": OCRVersion.PPOCRV5,
                       "Rec.model_type": ModelType.MOBILE}
        self._engine = RapidOCR(params=params)
        self._lock = threading.Lock()
        # The recognition model only loads on its first read: load it now, not in the first card's request.
        self.read_lines([np.zeros((48, 160, 3), np.uint8)])

    def read_lines(self, lines: list[np.ndarray]) -> list[tuple[str, float]]:
        # Batched only with lines of the same size: lines of different sizes are padded together and read worse.
        by_shape: dict[tuple, list[int]] = defaultdict(list)
        for i, line in enumerate(lines):
            by_shape[line.shape].append(i)
        reads: list[list[tuple[str, float]]] = [[] for _ in lines]
        with self._lock:
            for group in by_shape.values():
                out = self._engine.recognize_txt([lines[i] for i in group])
                for i, txt, score in zip(group, out.txts or (), out.scores or ()):
                    reads[i] = [(txt, score)]
        return [read for line_reads in reads for read in line_reads]

    def find_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        """Only the lines shaped like a card number are read (LINE_RATIO): reading the long lines of rules text took
        over half the time, and they never hold the number."""
        from rapidocr.utils.process_img import get_rotate_crop_image

        engine = self._engine
        with self._lock:
            img, _ = engine.preprocess_img(engine.load_img(image))
            det = engine._load_det_model()(img)
            if det.boxes is None:
                return []
            # Cut from the full-size image, so the small number is read sharp.
            sx, sy = image.shape[1] / img.shape[1], image.shape[0] / img.shape[0]
            lines = [get_rotate_crop_image(image, (box * (sx, sy)).astype(np.float32)) for box in det.boxes]
            lines = [line for line in lines if LINE_RATIO[0] <= line.shape[1] / line.shape[0] <= LINE_RATIO[1]]
            if not lines:
                return []
            lines, _ = engine.cls_and_rotate(lines)
            # The lines differ in width, and a batch is stretched to its widest: one at a time is far quicker.
            out = [engine.recognize_txt([line]) for line in lines]
        return [(t, s) for o in out for t, s in zip(o.txts or (), o.scores or ()) if s >= MIN_SCORE]

@functools.cache
def _rarity_pool() -> ThreadPoolExecutor:
    """Lazy worker thread for scoring rarities alongside edition OCR."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="iris-rarity")


class Rarities(Protocol):
    def scores(self, card: Image.Image) -> dict[str, float]:
        """Each rarity known, with how likely the card is to be it."""


class CardReader:
    """Reads a card's number, and with make_rarities its rarity, off a photo, and whether it says 1st Edition. The OCR
    engine, the fast number reader, the artwork index, the rarity model and the index of known numbers are made on
    first use, or ahead of it by warm() (leaving the OCR fallback lazy when the fast number reader is available); the
    index is made again once a set's card list is saved. describe(number) says how many rarities the card is listed in
    and whether its set was printed in both editions, so the rarity and the edition are only read when they decide
    something; without it, the rarity always is and the edition never."""

    # Thresholds for accepting a CTC read narrowed to the top-K artwork-matching cards' printings.
    ART_MIN_SURE = -0.35
    ART_MIN_GAP = 1.0
    # Artwork matches within ART_NEAR of the best count as the card; at ART_SURE (with ART_SURE_MARGIN lead over #2)
    # the artwork is surely the card's, and the looser ART_SURE_MIN_* do (on the binder's photos, no wrong reads).
    ART_NEAR = 0.05
    ART_SURE = 0.82
    ART_SURE_MARGIN = 0.15
    ART_SURE_MIN_SURE = -0.5
    ART_SURE_MIN_GAP = 1.5

    def __init__(self, store, make_ocr: Callable[[], Ocr], make_rarities: Callable[[], Rarities] | None = None,
                 describe: Callable[[str], tuple[int, bool]] | None = None,
                 make_numread: Callable[[], object] | None = None,
                 make_art: Callable[[], object] | None = None,
                 make_edition: Callable[[], object] | None = None):
        self._store = store
        self._make_ocr = make_ocr
        self._describe = describe
        self._ocr: Ocr | None = None
        self._ocr_lock = threading.Lock()
        self._make_rarities = make_rarities
        self._rarities: Rarities | None = None
        self._make_numread = make_numread
        self._numread = None
        self._make_art = make_art
        self._art = None
        self._make_edition = make_edition
        self._edition = None
        self._index: tuple[int, NumberIndex] | None = None
        self._rebuild: threading.Thread | None = None
        self._rebuild_lock = threading.Lock()

    def warm(self) -> None:
        numread = self._numread_model()
        self._edition_model()
        if numread is None:
            self._engine()
        self.rarity_model()
        self.art_index()
        ml_session()
        self._numbers()

    def _once(self, attr: str, make: Callable[[], object] | None):
        """What's kept in attr, made by make on first use; None when there's no make."""
        with self._ocr_lock:
            if getattr(self, attr) is None and make is not None:
                setattr(self, attr, make())
            return getattr(self, attr)

    def _engine(self) -> Ocr:
        return self._once("_ocr", self._make_ocr)

    def _numread_model(self):
        return self._once("_numread", self._make_numread)

    def _edition_model(self):
        return self._once("_edition", self._make_edition)

    def art_index(self):
        return self._once("_art", self._make_art)

    def rarity_model(self) -> Rarities | None:
        return self._once("_rarities", self._make_rarities)

    def _make_index(self, version: int) -> None:
        self._index = (version, NumberIndex(self._store.card_numbers()))

    def _numbers(self) -> NumberIndex:
        """The index of known numbers. Making it takes seconds on a busy NAS, so once there is one, a stale one is made
        again in the background and a read waits at most INDEX_WAIT for it, using the old one after that."""
        version = self._store.lists_saved
        known = self._index
        if known is not None and known[0] == version:
            return known[1]
        with self._rebuild_lock:
            if self._rebuild is None or not self._rebuild.is_alive():
                self._rebuild = threading.Thread(target=self._make_index, args=(version,), name="number-index",
                                                 daemon=True)
                self._rebuild.start()
            rebuild = self._rebuild
        rebuild.join(None if known is None else INDEX_WAIT)
        if self._index is None:
            raise RuntimeError("Couldn't load the known card numbers.")
        return self._index[1]

    def read(self, img: Image.Image, *, need_rarity: bool = True,
             on_crop: Callable[[Image.Image], None] | None = None) -> dict:
        """{"number": the known number read, or None; "read": the likeliest raw read, for typing over, or None;
        "rarities": with a number and a rarity model, how likely the card is to be each rarity, when its card is listed
        in more than one, else None}, plus, when the card's set was printed in both editions, "edition": "first" if the
        card says 1st Edition and "edition_score", how likely it is to be 1st Edition (left out when nothing tells)."""
        index, owned = self._numbers(), self._store.owned_set_codes()
        # The card is found in the photo once, for the number, the artwork, the rarity and the edition alike. An outline
        # round only part of the card reads nothing: the card is then looked at the other ways before giving up.
        out = None
        first_crop: Image.Image | None = None
        for found in finds(img):
            if first_crop is None and found[0] is not None:
                first_crop = found[0]
            again = self._read(img, need_rarity, found, index, owned)
            if again["number"] is not None:
                if on_crop is not None and found[0] is not None:
                    on_crop(found[0])
                return again
            out = out or again
        if on_crop is not None and first_crop is not None:
            on_crop(first_crop)
        return out

    def _read(self, img: Image.Image, need_rarity: bool, found: tuple, index: NumberIndex, owned: Collection[str]) -> dict:
        view = best_view(found)

        number: str | None = None
        raw: str | None = None
        lps = None
        rotated = False

        art, rmodel = self.art_index(), self.rarity_model()

        # The rarity model's features of the card, as photographed or turned upside down, each way round worked out
        # once (~100 ms on the NAS). The artwork check only needs the artwork's quarter of them, which judge() works out
        # alone unless they're there already, as most cards are listed in one rarity and never need the rest.
        feats_by_rot: dict[bool, np.ndarray] = {}
        art_by_rot: dict[bool, np.ndarray] = {}
        view_turned: Image.Image | None = None

        def view_for(rot: bool) -> Image.Image:
            nonlocal view_turned
            if not rot:
                return view
            if view_turned is None:
                view_turned = view.rotate(180)
            return view_turned

        def feats(rot: bool) -> np.ndarray:
            if rot not in feats_by_rot:
                art_vec = art_by_rot.get(rot)
                if art_vec is not None and hasattr(rmodel, "features_with_art"):
                    feats_by_rot[rot] = rmodel.features_with_art(view_for(rot), art_vec)
                else:
                    feats_by_rot[rot] = rmodel.features(view_for(rot))
            return feats_by_rot[rot]

        @functools.cache
        def judge(rot: bool) -> Callable[[str], bool]:
            # Only the artwork's features are needed here: the rest are worked out later if the rarity is read.
            if rot in feats_by_rot:
                art_vec = rmodel.art_vector(feats_by_rot[rot])
                if art_vec.shape[0] != getattr(art, "dim", art_vec.shape[0]):
                    # The index lives in another embedder's space (e.g. art.onnx): the rarity features'
                    # artwork slot can't judge it, so the artwork goes through its own model.
                    art_vec = rmodel.art_features(view_for(rot))
            else:
                art_vec = art_by_rot[rot] = rmodel.art_features(view_for(rot))
            return art.judge(art_vec)

        @functools.cache
        def art_ok(number: str, rot: bool) -> bool:
            """Whether the photo's artwork could be the number's card's; True when there's nothing to tell by."""
            if art is None or rmodel is None or (title := self._store.title_of(number)) is None:
                return True
            if hasattr(art, "compatible") and not art.compatible(rmodel):
                return True
            return judge(rot)(title)

        # Fast path: custom RGB ONNX number reader (~1.8 ms) skips RapidOCR when sure & well ahead of #2. Its sure
        # reads were still wrong about 1 in 100 times, nearly always naming a card with other artwork: when the
        # artwork index says the card's artwork isn't that card's, RapidOCR reads it instead.
        numread = self._numread_model()
        if numread is not None and found[0] is not None:
            cand, sure_score, gap, lps, cand_rot = numread.read_oriented(found[0], index, owned)
            taken = numread.acceptance(cand, sure_score, gap)
            if taken == "take" or (taken == "if_art" and art_ok(cand, cand_rot)):
                number, rotated = cand, cand_rot
            elif hasattr(numread, "read_pendulum_oriented"):
                pcand, psure, pgap, _, prot = numread.read_pendulum_oriented(found[0], index, owned)
                ptaken = numread.acceptance(pcand, psure, pgap)
                if ptaken == "take" or (ptaken == "if_art" and art_ok(pcand, prot)):
                    number, rotated = pcand, prot

        # Fallback to RapidOCR strips / text search whenever the fast reader wasn't sure.
        if number is None:
            matches: dict[str, list[tuple[float, str]]] = {}
            sure = lambda reads: best_number(reads, index, owned, SURE_COST, matches) is not None
            reads, ocr_rot = _read_photo_oriented(img, self._engine(), sure, found)
            number = best_number(reads, index, owned, matches=matches, accept=lambda n: art_ok(n, ocr_rot))
            if number is not None:
                rotated = ocr_rot
            raw = max(reads, key=lambda r: r[1])[0] if reads else None

        # Artwork + exact CTC fusion recovery when both primary readers missed (e.g. glare over half the set code).
        if number is None and numread is not None and art is not None and rmodel is not None:
            decoupled_art = str(getattr(art, "embedder", "") or "").startswith("art:")
            # Reuse cached artwork vector when already computed; skip rarity.onnx when art.onnx is decoupled.
            if False in art_by_rot and hasattr(art, "search_vector") and art.compatible(rmodel):
                hits = art.search_vector(art_by_rot[False], top_k=40)
                if not hits or hits[0][1] < ROTATE_THRESHOLD:
                    turned_vec = art_by_rot.get(True)
                    if turned_vec is None:
                        turned_vec = art_by_rot[True] = rmodel.art_features(view_for(True))
                    turned = art.search_vector(turned_vec, top_k=40)
                    if turned and (not hits or turned[0][1] > hits[0][1]):
                        hits = turned
            else:
                art_feats = feats_by_rot.get(False) if decoupled_art else feats(False)
                hits = art.match(view, rmodel, top_k=40, features=art_feats)
            top = hits[0][1] if hits else 0.0
            second = hits[1][1] if len(hits) > 1 else 0.0
            art_is_sure = top >= self.ART_SURE and (top - second) >= self.ART_SURE_MARGIN
            # Only the cards whose artwork matches about as well as the best: the rest's numbers are just lookalikes
            # to the number reader, which picked another card's number over the right one.
            if candidates := self._store.numbers_for_titles([t for t, s in hits if s >= top - self.ART_NEAR]):
                if lps is None or lps[1] is None:
                    lps = numread.log_probs_both(view)
                art_num, art_sure, art_gap, art_rot = numread.read_candidates_oriented(lps, candidates)
                # When the artwork is surely the card's, a fainter read of its number is enough (especially with a huge gap).
                min_sure, min_gap = (self.ART_SURE_MIN_SURE, self.ART_SURE_MIN_GAP) if art_is_sure else (
                    self.ART_MIN_SURE, self.ART_MIN_GAP)
                if art_num is not None and (
                    (art_sure >= min_sure and art_gap >= min_gap)
                    or (art_is_sure and art_sure >= -0.85 and art_gap >= 6.0)
                ):
                    number, rotated = art_num, art_rot

        out = {"number": number, "read": None if number else raw, "rarities": None}
        if not number:
            return out

        # Flip upside-down cards upright so the 1st Edition strips read the right end of the card (the rarity is scored
        # on the card turned upright too).
        if rotated:
            found = (found[0].rotate(180) if found[0] is not None else None,
                     found[1],
                     found[2].rotate(180) if found[2] is not None else None)
        listed, two_editions = self._describe(number) if self._describe else (2, False)
        model = self.rarity_model() if need_rarity and listed > 1 else None

        def score_rarity():
            if model is None:
                return None
            if rotated in feats_by_rot or (rotated in art_by_rot and hasattr(model, "features_with_art")):
                return model.scores_from_features(feats(rotated), card=view_for(rotated))
            return model.scores(view_for(rotated))

        if not two_editions:
            out["rarities"] = score_rarity()
            return out
        from app.editionread import edition

        # The rarity model and the edition check are separate engines, so they run concurrently.
        rarities = _rarity_pool().submit(score_rarity) if model else None
        first, odds = edition(img, self._engine(), found, self._edition_model())
        out["rarities"] = rarities.result() if rarities else None
        if first:
            out["edition"] = "first"
        if odds is not None:
            out["edition_score"] = round(float(odds), 4)
        return out
