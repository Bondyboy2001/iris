"""Turns the reader's output into a known card number, and says how sure it is.

The few likeliest texts are found by a CTC prefix beam search; each is matched to the known numbers near it (as a
RapidOCR read is, forgiving look-alike characters); and each of those numbers is scored by how likely the reader makes
exactly its text (CTC's own probability of it). The best wins, when it's both likely enough and well ahead of the next.
"""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F

from data import ALPHABET, encode

NEG = -1e30


def _add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def beam(log_probs: torch.Tensor, width: int = 8) -> list[tuple[str, float]]:
    """The likeliest texts in one band's (columns, classes) log-probabilities, with their log-probabilities."""
    lp = log_probs.tolist()
    beams = {(): (0.0, NEG)}  # text -> (ending in blank, ending in its last character)
    for column in lp:
        top = sorted(range(len(column)), key=column.__getitem__, reverse=True)[:6]
        nxt = defaultdict(lambda: (NEG, NEG))
        for text, (pb, pnb) in beams.items():
            total = _add(pb, pnb)
            b, nb = nxt[text]
            nxt[text] = (_add(b, total + column[0]), nb)
            for c in top:
                if c == 0:
                    continue
                longer = text + (c,)
                b2, nb2 = nxt[longer]
                if text and text[-1] == c:  # a doubled character needs a blank between
                    nxt[longer] = (b2, _add(nb2, pb + column[c]))
                    b3, nb3 = nxt[text]
                    nxt[text] = (b3, _add(nb3, pnb + column[c]))
                else:
                    nxt[longer] = (b2, _add(nb2, total + column[c]))
        beams = dict(sorted(nxt.items(), key=lambda kv: _add(*kv[1]), reverse=True)[:width])
    return [("".join(ALPHABET[c - 1] for c in text), _add(*p)) for text, p in beams.items()]


def likelihoods(log_probs: torch.Tensor, texts: list[str]) -> list[float]:
    """CTC's log-probability of each text in one band's (columns, classes) log-probabilities."""
    if not texts:
        return []
    t = log_probs.shape[0]
    lp = log_probs[:, None].expand(t, len(texts), -1).contiguous()
    targets = [encode(x) for x in texts]
    nll = F.ctc_loss(lp, torch.tensor(sum(targets, [])), torch.full((len(texts),), t, dtype=torch.long),
                     torch.tensor([len(x) for x in targets]), reduction="none", zero_infinity=True)
    return (-nll).tolist()


def read(log_probs: torch.Tensor, index, owned, width: int = 8) -> tuple[str | None, float, float]:
    """(the known number read, or None; its log-probability per character; how far ahead of the next it is)."""
    texts = beam(log_probs, width)
    numbers = []
    for text, _ in texts:
        if text:
            numbers += [n for _, n in index.match(text, owned)[:5]]
    numbers = list(dict.fromkeys(n for n in numbers if all(c in ALPHABET for c in n)))
    if not numbers:
        return None, NEG, 0.0
    scores = likelihoods(log_probs, numbers)
    order = sorted(range(len(numbers)), key=scores.__getitem__, reverse=True)
    best = order[0]
    gap = scores[best] - scores[order[1]] if len(order) > 1 else 20.0
    return numbers[best], scores[best] / len(numbers[best]), gap
