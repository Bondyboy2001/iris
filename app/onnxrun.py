"""What the app's ONNX models share: how a session is made, and the thresholds kept beside a model."""

import json
import os
from pathlib import Path


def _providers(available: list[str] | None = None, model_name: str = "") -> list[str]:
    """Execution providers for ONNX sessions, defaulting to CPUExecutionProvider unless IRIS_ONNX_PROVIDERS is set."""
    raw = os.environ.get("IRIS_ONNX_PROVIDERS", "").strip()
    if not raw:
        return ["CPUExecutionProvider"]
    if available is None:
        import onnxruntime as ort

        available = ort.get_available_providers()
    avail = set(available)
    excluded = {p.strip() for p in os.environ.get("IRIS_OPENVINO_EXCLUDE", "").split(",") if p.strip()}
    chosen = [
        p for p in (part.strip() for part in raw.split(","))
        if p and p in avail and not (p == "OpenVINOExecutionProvider" and model_name in excluded)
    ]
    if "CPUExecutionProvider" not in chosen and (not available or "CPUExecutionProvider" in avail):
        chosen.append("CPUExecutionProvider")
    return chosen or ["CPUExecutionProvider"]


def _provider_options(providers: list[str], threads: int) -> list[dict]:
    """Per-provider options so OpenVINO respects the NAS thread budget and caches compiled graphs."""
    opts: list[dict] = []
    for p in providers:
        if p == "OpenVINOExecutionProvider":
            ov: dict[str, object] = {
                "device_type": os.environ.get("IRIS_OPENVINO_DEVICE", "CPU"),
                "num_of_threads": threads,
            }
            if cache := os.environ.get("IRIS_OPENVINO_CACHE", "/tmp/ov_cache").strip():
                ov["cache_dir"] = cache
            opts.append(ov)
        else:
            opts.append({})
    return opts


def session(path: Path, threads: int):
    """A CPU session on that many threads. They sleep while waiting, as the OCR's sessions do: spinning threads fight
    the NAS's other work."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = _providers(ort.get_available_providers(), model_name=path.name)
    return ort.InferenceSession(
        str(path),
        options,
        providers=providers,
        provider_options=_provider_options(providers, threads),
    )


def thresholds(path: Path, **defaults: float) -> dict[str, float]:
    """The named numbers in the JSON file at path, each falling back to its default when the file or the number isn't
    there or doesn't read."""
    try:
        meta = json.loads(path.read_text())
        return {k: float(meta.get(k, d)) for k, d in defaults.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return dict(defaults)
