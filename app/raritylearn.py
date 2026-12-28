"""Linear rarity head training and cross-validation for rarityread."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from app.ml import MODEL_DIR as SHIPPED_DIR
from app.rarityread import FOIL_DIM

log = logging.getLogger("iris.raritylearn")

BACKBONE_KEY = "__backbone__"
HEAD = "rarity.json"
PRIOR = "rarity-prior.json"
# L2 inverse regularisation strength (matches scikit-learn's C); 0.05 performed best in CV.
C = 0.05
# Higher effective L2 budget for the compact foil/texture physics block vs the 2048-5120 backbone dims.
FOIL_BOOST = 2.0
# Soft transfer weight for the scan-pretrained prior (shrinks low-count rarities and enables zero-shot rarities).
PRIOR_ALPHA = 0.35
STEPS = 600
FOLDS = 5


def load_prior(backbone: str, model_dir: Path = SHIPPED_DIR) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Loads models/rarity-prior.json when present and matching backbone, else None."""
    try:
        doc = json.loads((model_dir / PRIOR).read_text())
    except (OSError, ValueError):
        return None
    if doc.get("backbone") != backbone:
        log.warning("Rarity prior is for backbone %s, not %s: learning without it", doc.get("backbone"), backbone)
        return None
    return doc["classes"], np.array(doc["weight"], np.float32), np.array(doc["bias"], np.float32)


def fit(X: np.ndarray, y: list[str], weight: float = 1 / C,
        prior: tuple[list[str], np.ndarray, np.ndarray] | None = None,
        prior_alpha: float = PRIOR_ALPHA,
        feature_scale: np.ndarray | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Multinomial logistic regression on standardised features, folded back to raw features: (classes, W, b).

    When a scan-pretrained prior is supplied, seen classes shrink toward prior_alpha * W_prior instead of 0, and
    unseen rarities from the prior are kept so rare/new rarities can be predicted zero-shot."""
    classes = sorted(set(y))
    mean, scale = X.mean(0), X.std(0)
    scale[scale == 0] = 1
    eff_scale = scale / np.asarray(feature_scale, np.float32) if feature_scale is not None else scale
    Z = (X - mean) / eff_scale
    n, d = Z.shape
    Y = np.zeros((n, len(classes)), np.float32)
    Y[np.arange(n), [classes.index(c) for c in y]] = 1
    l2 = weight / n  # scikit-learn's objective (C * summed loss + 0.5 * |w - w_prior|^2) per sample

    W_prior = np.zeros((d, len(classes)), np.float32)
    b_prior = np.zeros(len(classes), np.float32)
    prior_map: dict[str, tuple[np.ndarray, float]] = {}
    if prior is not None and prior_alpha > 0:
        p_classes, p_W, p_b = prior
        if p_W.shape[1] == d:
            for idx, c in enumerate(p_classes):
                prior_map[c] = (p_W[idx], float(p_b[idx]))
            for j, c in enumerate(classes):
                if c in prior_map:
                    w_raw, b_raw = prior_map[c]
                    W_prior[:, j] = prior_alpha * w_raw * eff_scale
                    b_prior[j] = prior_alpha * (b_raw + float(w_raw @ mean))

    # When n < d, W - W_prior stays in the row space of Z (W = W_prior + Z.T @ A), so iterating on the (n, n) Gram
    # matrix K = Z @ Z.T gives exact same iterates with ~2d/n fewer FLOPs per step.
    if n < d:
        K = Z @ Z.T
        base_logits = Z @ W_prior
        u = np.ones(n, np.float32)
        for _ in range(30):
            u = K @ u
            u /= np.linalg.norm(u)
        step = np.float32(1 / (0.5 * float(u @ (K @ u)) / n + l2))
        l2_f = np.float32(l2)
        inv_n = np.float32(1.0 / n)
        A = np.zeros((n, len(classes)), np.float32)
        b = b_prior.copy()
        Ap, bp = A, b
        for t in range(1, STEPS + 1):
            momentum = np.float32((t - 1) / (t + 2))
            Al = A + momentum * (A - Ap)
            bl = b + momentum * (b - bp)
            P = K @ Al
            P += base_logits
            P += bl
            P -= P.max(1, keepdims=True)
            np.exp(P, out=P)
            P /= P.sum(1, keepdims=True)
            P -= Y
            P *= inv_n
            Ap, bp = A, b
            b = bl - step * P.sum(0)
            P += l2_f * Al
            A = Al - step * P
        W = W_prior + Z.T @ A
    else:
        v = np.ones(d, np.float32)
        for _ in range(30):
            v = Z.T @ (Z @ v)
            v /= np.linalg.norm(v)
        step = np.float32(1 / (0.5 * float(np.linalg.norm(Z @ v)) ** 2 / n + l2))
        l2_f = np.float32(l2)
        inv_n = np.float32(1.0 / n)
        W = W_prior.copy()
        b = b_prior.copy()
        Wp, bp = W, b
        for t in range(1, STEPS + 1):
            momentum = np.float32((t - 1) / (t + 2))
            Wl, bl = W + momentum * (W - Wp), b + momentum * (b - bp)
            P = Z @ Wl
            P += bl
            P -= P.max(1, keepdims=True)
            np.exp(P, out=P)
            P /= P.sum(1, keepdims=True)
            P -= Y
            P *= inv_n
            Wp, bp = W, b
            W = Wl - step * (Z.T @ P + l2_f * (Wl - W_prior))
            b = bl - step * P.sum(0)
    W_out = (W / eff_scale[:, None]).T
    b_out = b - W_out @ mean

    unseen = [c for c in sorted(prior_map) if c not in classes]
    if unseen:
        extra_W = np.stack([prior_alpha * prior_map[c][0] for c in unseen], axis=0)
        extra_b = np.array([prior_alpha * prior_map[c][1] for c in unseen], dtype=np.float32)
        all_classes = sorted(classes + unseen)
        full_W = np.zeros((len(all_classes), d), np.float32)
        full_b = np.zeros(len(all_classes), np.float32)
        for i, c in enumerate(classes):
            k = all_classes.index(c)
            full_W[k], full_b[k] = W_out[i], b_out[i]
        for i, c in enumerate(unseen):
            k = all_classes.index(c)
            full_W[k], full_b[k] = extra_W[i], extra_b[i]
        return all_classes, full_W, full_b
    return classes, W_out, b_out


def head(classes: list[str], W: np.ndarray, b: np.ndarray, **about) -> dict:
    return {"classes": classes, "weight": np.round(W, 7).tolist(), "bias": np.round(b, 7).tolist(), **about}


def choose(classes: list[str], W: np.ndarray, b: np.ndarray, x: np.ndarray, listed: list[str]) -> str | None:
    logits = W @ x + b
    known = [i for i, c in enumerate(classes) if c in listed]
    return classes[max(known, key=lambda i: logits[i])] if known else None


def _foil_scale(d: int) -> np.ndarray | None:
    """Boosts the trailing 29-d foil physics block when feature vectors carry the full backbone + foil layout."""
    if d <= FOIL_DIM * 2 or FOIL_BOOST == 1.0:
        return None
    fs = np.ones(d, dtype=np.float32)
    fs[-FOIL_DIM:] = FOIL_BOOST
    return fs


def held_out(X: np.ndarray, items: list[dict],
             prior: tuple[list[str], np.ndarray, np.ndarray] | None = None) -> tuple[int, int, list[dict]]:
    """Card-grouped FOLDS-way cross-validation over multi-rarity cards: returns (right, total, misses)."""
    cards = sorted({it["card"] for it in items})
    fold = {c: int(hashlib.md5(c.encode()).hexdigest(), 16) % FOLDS for c in cards}
    fscale = _foil_scale(X.shape[1])
    right, total, misses = 0, 0, []
    for k in range(FOLDS):
        test = [i for i, it in enumerate(items) if fold[it["card"]] == k]
        train = [i for i, it in enumerate(items) if fold[it["card"]] != k]
        if not test or len({items[i]["rarity"] for i in train}) < 2:
            continue
        model = fit(X[train], [items[i]["rarity"] for i in train], prior=prior, feature_scale=fscale)
        for i in test:
            it = items[i]
            if len(it["listed"]) < 2:
                continue
            total += 1
            guess = choose(*model, X[i], it["listed"])
            if guess == it["rarity"]:
                right += 1
            else:
                misses.append({"photo": it["photo"], "rarity": it["rarity"], "guess": guess})
    return right, total, misses
