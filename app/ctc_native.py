"""Optional local accelerator built by sh rust/build-ctc.sh."""
import ctypes as ct
import sys
from pathlib import Path

import numpy as np


def _load():
    root = Path(__file__).resolve().parents[1] / "rust"
    ext = "dylib" if sys.platform == "darwin" else "so"
    path = root / "iris-server" / "target" / f"libiris_ctc.{ext}"
    try:
        sources = [root / "ctc_python.rs", root / "iris-server/src/vision/ctc.rs"]
        if any(src.stat().st_mtime_ns > path.stat().st_mtime_ns for src in sources):
            return None
        lib = ct.CDLL(str(path))
        ptr, size = ct.c_void_p, ct.c_size_t
        lib.beams.argtypes = [ptr, size, size, ct.c_char_p, size, ptr, ptr]
        lib.beams.restype = size
        lib.likelihoods.argtypes = [ptr, size, ct.c_char_p, size, size, ptr]
        lib.likelihoods.restype = ct.c_bool
        return lib
    except (OSError, AttributeError):
        return None


_lib = _load()


def supported(lp):
    return (_lib is not None and lp.dtype == np.float32 and lp.ndim == 2
            and 0 < lp.shape[0] <= 512 and lp.shape[1] == 38 and lp.flags.c_contiguous
            and lp.flags.aligned and np.isfinite(lp).all())


def beams(lp, width, prefixes):
    if not supported(lp) or not 1 <= width <= 64 or (prefixes and len(prefixes) > 512):
        return None
    # NumPy and Rust can select different labels when a row ties at the cutoff.
    k = 6 if prefixes is None else 10
    ranked = np.partition(-lp, (k - 1, k), axis=1)
    if np.any(ranked[:, k - 1] == ranked[:, k]):
        return None
    codes = None if prefixes is None else b"\0".join(map(bytes, prefixes))
    steps = len(lp)
    text = ct.create_string_buffer((steps + 1) * width)
    scores = (ct.c_double * width)()
    n = _lib.beams(lp.ctypes.data, steps, width, codes, len(codes or b""), text, scores)
    if not n or any(scores[i] == scores[i-1] for i in range(1, n)):
        return None
    raw = text.raw
    return [(raw[i*(steps+1):(i+1)*(steps+1)].split(b"\0", 1)[0].decode("ascii"), scores[i]) for i in range(n)]


def likelihoods(lp, texts):
    if not supported(lp) or not texts:
        return None
    labels = "\0".join(texts).encode("ascii")
    scores = (ct.c_double * len(texts))()
    if _lib.likelihoods(lp.ctypes.data, len(lp), labels, len(labels), len(texts), scores):
        return list(scores)
    return None
