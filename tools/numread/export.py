"""Exports a trained RGB number reader to ONNX, checks it matches PyTorch, and benchmarks it on 2 CPU threads.

    uv run --with torch --with onnx python tools/numread/export.py ~/iris-train/numread run3 models/numread.onnx
"""

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import H, W, band
from model import NumberReader


def main(cache: Path, name: str, dest: Path | None = None, seq_type: str = "lstm", quantize: bool = False) -> None:
    state = torch.load(cache / f"{name}.pt", map_location="cpu", weights_only=True)
    if seq_type == "lstm" and any(k.startswith("rnn.encoder.") for k in state):
        seq_type = "transformer"
    model = NumberReader(seq_type=seq_type)
    model.load_state_dict(state)
    model.eval()
    out = dest if dest is not None else cache / f"{name}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    export_path = out.with_suffix(".fp32.onnx") if quantize else out
    torch.onnx.export(model, torch.zeros(1, 3, H, W), str(export_path), input_names=["bands"], output_names=["log_probs"],
                      dynamic_axes={"bands": {0: "n"}, "log_probs": {0: "n"}}, opset_version=17, dynamo=False)
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(export_path), str(out), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])
        export_path.unlink(missing_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(out), options, providers=["CPUExecutionProvider"])

    regions = np.load(cache / "photo_regions.npy", mmap_mode="r")
    sample = np.stack([band(np.asarray(regions[i])) for i in range(min(16, len(regions)))])
    x = sample.transpose(0, 3, 1, 2).astype(np.float32)
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    got = session.run(None, {"bands": x})[0]
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB, max diff {np.abs(got - want).max():.2e}")
    for n in (1, 2):
        session.run(None, {"bands": x[:n]})
        start = time.perf_counter()
        for _ in range(50):
            session.run(None, {"bands": x[:n]})
        print(f"{n} band(s) a read: {(time.perf_counter() - start) / 50 * 1000:.1f} ms on 2 CPU threads")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("name")
    ap.add_argument("dest", type=Path, nargs="?", default=None)
    ap.add_argument("--seq", default="lstm")
    ap.add_argument("--quantize", action="store_true")
    a = ap.parse_args()
    main(a.cache.expanduser(), a.name, a.dest.expanduser() if a.dest else None, seq_type=a.seq, quantize=a.quantize)
