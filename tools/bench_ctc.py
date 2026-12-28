"""Run from iris with uv run python tools/bench_ctc.py after sh rust/build-ctc.sh."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ctc_native, numread

lib = ctc_native._lib
assert lib is not None
rng = np.random.default_rng(134)
prefixes = numread._code_prefixes(["LOB", "SDK", "ABCD", "DCR", "IOC"])


def bench(label, call, loops):
    times = [[], []]
    for i in range(17):
        for mode in (i % 2, 1 - i % 2):
            ctc_native._lib = lib if mode else None
            start = perf_counter_ns()
            for _ in range(loops):
                call()
            if i >= 4:
                times[mode].append((perf_counter_ns() - start) / (1000 * loops))
    ctc_native._lib = lib
    before, after = map(median, times)
    print(f"{label}: {before:.1f} -> {after:.1f} us ({before/after:.2f}x)")


def sample(t):
    x = rng.normal(size=(t, 38)).astype(np.float32)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


for t in [16, 48]:
    for _ in range(12):
        lp = sample(t)
        for codes in [None, prefixes]:
            ctc_native._lib = None
            expected = numread.beam_search(lp, 8, codes)
            ctc_native._lib = lib
            actual = numread.beam_search(lp, 8, codes)
            assert [x[0] for x in expected] == [x[0] for x in actual]
            np.testing.assert_allclose([x[1] for x in expected], [x[1] for x in actual], atol=1e-10)
        names = [f"LOB-EN{i:03}" for i in range(128)]
        ctc_native._lib = None
        old = numread._ctc_log_probs_batch(lp, names)
        ctc_native._lib = lib
        np.testing.assert_allclose(old, numread._ctc_log_probs_batch(lp, names), rtol=1e-12, atol=1e-10)
    for codes in [None, prefixes]:
        assert ctc_native.beams(lp, 8, codes) is not None
        bench(f"beam {t} constrained={codes is not None}", lambda: numread.beam_search(lp, 8, codes), 3)
    for n in (1, 8, 32, 128):
        bench(f"scores {t} x {n}", lambda: numread._ctc_log_probs_batch(lp, names[:n]), 4)
assert ctc_native.beams(np.zeros_like(lp), 8, None) is None
