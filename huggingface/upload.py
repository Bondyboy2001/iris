"""Audits model hash alignment and uploads the Iris ONNX suite to Hugging Face Hub.

    python huggingface/upload.py --repo-id <user>/iris-yugioh-vision --models models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def audit_models(models_dir: Path) -> list[str]:
    issues: list[str] = []
    hashes: dict[str, str] = {}
    for name in ("art.onnx", "cardcrop-web.onnx", "edition.onnx", "numread.onnx", "rarity.onnx"):
        p = models_dir / name
        if not p.is_file():
            issues.append(f"Missing model: {p}")
        else:
            hashes[name] = sha256_prefix(p)

    for json_name, onnx_name in (
        ("rarity.json", "rarity.onnx"),
        ("rarity-prior.json", "rarity.onnx"),
    ):
        jp = models_dir / json_name
        if not jp.is_file():
            issues.append(f"Missing head: {jp}")
            continue
        doc = json.loads(jp.read_text())
        got = doc.get("backbone")
        exp = hashes.get(onnx_name)
        if exp and got != exp:
            issues.append(f"Hash mismatch: {json_name} backbone={got} != {onnx_name}={exp}")

    idx_path = models_dir / "artindex.npz"
    if not idx_path.is_file():
        issues.append(f"Missing index: {idx_path}")
    elif "art.onnx" in hashes:
        z = np.load(idx_path, allow_pickle=False)
        got = str(z["embedder"]) if "embedder" in z.files else None
        exp = f"art:{hashes['art.onnx']}"
        if got != exp:
            issues.append(f"Embedder mismatch: artindex.npz embedder={got} != {exp}")
    return issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit and upload Iris models to Hugging Face Hub")
    ap.add_argument("--repo-id", required=True, help="Target HF model repo (e.g. username/iris-yugioh-vision)")
    ap.add_argument("--models", type=Path, default=Path("models"), help="Directory containing *.onnx and heads")
    ap.add_argument("--allow-stale", action="store_true", help="Upload even if backbone hash mismatches are detected")
    ap.add_argument("--dry-run", action="store_true", help="Stage files and run audit without uploading")
    args = ap.parse_args()

    issues = audit_models(args.models)
    if issues:
        print("Audit issues found:")
        for iss in issues:
            print(f"  - {iss}")
        if not args.allow_stale:
            raise SystemExit("Refusing to upload with mismatched hashes (re-run Colab or pass --allow-stale).")
    else:
        print("Audit passed: all 5 ONNX models, heads, and artindex.npz hashes match.")

    hf_root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in sorted(args.models.iterdir()):
            if f.is_file() and f.suffix in (".onnx", ".json", ".npz", ".pt", ".safetensors"):
                shutil.copy2(f, stage / f.name)
        for fname in ("README.md", "iris_vision.py", "requirements.txt"):
            shutil.copy2(hf_root / fname, stage / fname)
        license_path = hf_root.parent / "LICENSE"
        if license_path.exists():
            shutil.copy2(license_path, stage / "LICENSE")

        staged = sorted(p.name for p in stage.iterdir())
        print(f"Staged {len(staged)} files: {', '.join(staged)}")
        if args.dry_run:
            return

        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(stage), repo_id=args.repo_id, repo_type="model")
        print(f"Uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
