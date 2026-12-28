"""Artwork-based card identification using the embedder ArtIndex was built on (models/artindex.npz
records it: the dedicated art model `models/art.onnx`, or the rarity backbone for older indexes).

Matches a straightened card's artwork embedding against an L2-normalised index of known card artworks,
narrowing 295k+ catalog entries down to the printings of the top-K matching cards. The embedder comes from
RarityModel.art_features(), which delegates to art.onnx when it's shipped.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from app.ml import MODEL_DIR

INDEX_FILE = "artindex.npz"

# If upright similarity is below this, also try 180°-rotated in case the card was photographed upside down.
ROTATE_THRESHOLD = 0.68
# A number read is doubted when its card's artwork is less like the photo's than this, or further than this behind the
# artwork most like it. Set on the binder's 703 photos with each photo's own entry left out: they caught 5 of the fast
# reader's 6 wrong reads (the sixth was the same card's other printing) and doubted 10 of its 583 right ones.
MIN_OWN_SIM = 0.45
MAX_BEHIND = 0.28


class ArtIndex:
    """In-memory cosine-similarity index mapping artwork embeddings to official card titles."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        data = np.load(model_dir / INDEX_FILE, allow_pickle=False)
        vecs = data["vectors"].astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self._vectors = np.ascontiguousarray(vecs / norms, dtype=np.float32)
        self._titles: list[str] = [str(t) for t in data["titles"].tolist()]
        # Which embedder built the vectors ("art:<hash>" or "rarity:<hash>"); None for pre-tag indexes.
        self.embedder: str | None = str(data["embedder"]) if "embedder" in data.files else None
        # An index built with --whiten holds whitened vectors; queries come in as the embedder makes them (dim long).
        whitened = "whiten_mat" in data.files
        self._mean = data["whiten_mean"].astype(np.float32) if whitened else None
        self._mat = data["whiten_mat"].astype(np.float32) if whitened else None
        self.dim = int(self._mat.shape[0]) if whitened else int(self._vectors.shape[1]) if self._vectors.ndim == 2 else 0
        rows: dict[str, list[int]] = {}
        for i, title in enumerate(self._titles):
            rows.setdefault(title, []).append(i)
        self._rows = {title: np.array(r) for title, r in rows.items()}

    def _query(self, vecs: np.ndarray) -> np.ndarray:
        """Artwork vectors (one, or a row each) put into the index's space and L2-normalised."""
        v = vecs.astype(np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
        if self._mat is not None:
            v = (v - self._mean) @ self._mat
            v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
        return v

    def compatible(self, rarity_model) -> bool:
        """Whether rarity_model.art_features() produces vectors in this index's embedding space."""
        if self.embedder is None:
            return True
        embedder = getattr(rarity_model, "art_embedder", None)
        return embedder is not None and embedder() == self.embedder

    def _fits(self, sims: np.ndarray, best: float, title: str) -> bool:
        rows = self._rows.get(title)
        if rows is None:
            return True
        own = float(sims[rows].max())
        return own >= MIN_OWN_SIM and best - own <= MAX_BEHIND

    def judge(self, art_vec: np.ndarray) -> Callable[[str], bool]:
        """Whether the artwork could be a title's: False when it's far less like the title's artworks than the
        nearest card's (MIN_OWN_SIM, MAX_BEHIND), True when it's close or the title has no artwork indexed to tell by.
        The artwork is compared with the whole index once, so asking about many titles costs little more than one.
        A vector from another embedding space can't judge at all, so everything passes."""
        if art_vec.shape[-1] != self.dim:
            return lambda title: True
        sims = self._vectors @ self._query(art_vec)
        best = float(sims.max()) if len(sims) else 0.0
        return lambda title: self._fits(sims, best, title)

    def agree_many(self, art_vecs: np.ndarray, titles: list[str], chunk: int = 512) -> np.ndarray:
        """judge(art_vec)(title) for each artwork and its title, compared with the index in blocks rather than one at a time."""
        if art_vecs.shape[-1] != self.dim:
            return np.ones(len(titles), bool)
        out = np.empty(len(titles), bool)
        for start in range(0, len(titles), chunk):
            block = self._query(art_vecs[start:start + chunk])
            sims = block @ self._vectors.T
            for i, (row, title) in enumerate(zip(sims, titles[start:start + chunk])):
                out[start + i] = self._fits(row, float(row.max()), title)
        return out

    def search_vector(self, art_vec: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        """Top-K distinct card titles by max cosine similarity across their indexed artworks."""
        if not self._titles or art_vec.shape[-1] != self.dim:
            return []
        sims = self._vectors @ self._query(art_vec)
        # Inspect enough rows to collect top_k distinct titles (cards with alt arts have multiple rows).
        probe = min(len(sims), max(top_k * 4, 64))
        idx = np.argpartition(-sims, probe - 1)[:probe]
        idx = idx[np.argsort(-sims[idx])]
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for i in idx:
            title = self._titles[int(i)]
            if title not in seen:
                seen.add(title)
                out.append((title, float(sims[int(i)])))
                if len(out) >= top_k:
                    break
        return out

    @staticmethod
    def _embed(card: Image.Image, rarity_model) -> np.ndarray:
        """The artwork embedding of a straightened card from whatever produces it."""
        if hasattr(rarity_model, "art_features"):
            return rarity_model.art_features(card)
        return rarity_model.art_vector(rarity_model.features(card))

    def match(self, card: Image.Image, rarity_model, top_k: int = 20,
              features: np.ndarray | None = None) -> list[tuple[str, float]]:
        """Matches a straightened card image (checking upside-down too when upright similarity is low).
        An index built on another embedder can't match at all, so nothing is returned."""
        if not self.compatible(rarity_model):
            return []
        if features is not None:
            art_vec = rarity_model.art_vector(features)
            if art_vec.shape[0] != self.dim:
                art_vec = self._embed(card, rarity_model)
        else:
            art_vec = self._embed(card, rarity_model)
        best = self.search_vector(art_vec, top_k=top_k)
        if not best or best[0][1] < ROTATE_THRESHOLD:
            turned_vec = self._embed(card.rotate(180), rarity_model)
            turned = self.search_vector(turned_vec, top_k=top_k)
            if turned and (not best or turned[0][1] > best[0][1]):
                return turned
        return best


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / INDEX_FILE).exists()
