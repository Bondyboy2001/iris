---
license: mit
library_name: onnx
tags:
  - computer-vision
  - trading-cards
  - yugioh
  - ocr
  - image-classification
  - image-retrieval
  - onnx
  - int8
pipeline_tag: image-classification
---

# Iris Yu-Gi-Oh! Card Vision Suite

A lightweight, CPU- and browser-friendly suite of **5 specialized ONNX models** (~20 MB total) for Yu-Gi-Oh! card recognition, artwork retrieval, rarity identification, and edition detection.

Originally built for Iris, a self-hosted card binder manager running on Rust (`axum` + `ort`) and ONNX Runtime Web (WASM SIMD).

## Models Included

| File | Task | Architecture | Size | Input Shape | Output Shape | Key Metric |
|---|---|---|---|---|---|---|
| `cardcrop-web.onnx` | 4-corner card detection & perspective crop | MobileNetV3-Small (INT8) | ~3.9 MB | `(1, 3, 256, 256)` | `(1, 9)` `[4×(x,y), logit]` | Rejects non-card backgrounds (`p < 0.7`) |
| `numread.onnx` | Set-code & card-number CTC OCR | RGB SE-CRNN + BiLSTM (SGM-trained) | ~1.8 MB | `(N, 3, 96, 224)` | `(N, 56, 38)` CTC log-probs | **97.5%** standalone (`1276/1309`), **0** ultra-sure errors (`1219/1219`) |
| `art.onnx` + `artindex.npz` | Artwork retrieval & glare-robust matching | ConvNeXtV2-Atto student (distilled from DINOv3-Small, Static QDQ INT8) | ~4.2 MB + ~3.9 MB (`int8` index) | `(N, 3, 224, 224)` | `(N, 384)` L2-normed | 11,213 indexed card artwork prototypes |
| `rarity.onnx` + `rarity.json` | Rarity / foil classification | ConvNeXtV2-Pico (Static QDQ INT8) + 29-d HSV/Sobel + 12-d 2D-FFT foil features | ~9.5 MB + ~1.9 MB | `(4, 3, 224, 224)` | `(4, 1280)` + linear head | **98.6%** held-out (`505/512` across 19 binder classes) |
| `edition.onnx` + `edition.json` | 1st Edition vs Unlimited detection | Tiny RGB CNN | ~0.37 MB | `(N, 3, 96, 192)` | `(N,)` logit | **98.8%** 5-fold grouped CV (`1189` binder fronts) |

## Quickstart (Python)

Install the lightweight inference dependencies (`requirements.txt`):

```bash
pip install -r requirements.txt
```

Run on any card photo (plus optional tilted front frames for foil disambiguation):

```python
from iris_vision import IrisScanner

scanner = IrisScanner(".")
result = scanner.scan("front.jpg")
print(result)
```

Or from the terminal:

```bash
python iris_vision.py front.jpg --models .
```

### Multi-Frame Foil Pooling (Recommended for Shiny Cards)

Single photos can hide holographic diffraction patterns depending on lamp angle. Passing 2–3 slightly tilted photos of the same card averages and re-normalizes the spatial + 2D-FFT foil embeddings with zero retraining:

```python
result = scanner.scan("front_angle1.jpg", extra_fronts=["front_angle2.jpg", "front_angle3.jpg"])
```

## Quickstart (Rust CLI)

The Iris Rust binary includes standalone zero-database CLI commands (`bench`, `scan`, `build-artindex`):

```bash
cargo run --release --manifest-path rust/iris-server/Cargo.toml -- bench --models models
cargo run --release --manifest-path rust/iris-server/Cargo.toml -- scan front.jpg --models models
```

## Limitations & Responsible Use

- **Domain:** Trained specifically on Yu-Gi-Oh! TCG/OCG cards (English, Japanese, Korean, European prints). Adapting to other TCGs (Pokémon, MTG, One Piece) requires retraining `cardcrop`, `numread`, `artindex`, and `rarity.json`.
- **Single-frame foil ambiguity:** Distinguishing closely related foil treatments (e.g., Super Rare vs Ultra Rare vs Secret Rare under diffused light) is physically limited in a single still image; use multi-frame tilt pooling or catalog rarity constraints when available.

## Licensing & Copyright Notice

- All model weights (`*.onnx`, `*.json`) and inference code (`iris_vision.py`, Rust server) are released under the **MIT License**.
- **No copyrighted card scans or third-party marketplace images** are distributed in this repository. `artindex.npz` stores only non-invertible `int8` 384-dimensional artwork feature vectors and public card titles, and can be rebuilt from your own scans using `iris-server build-artindex` or `tools/build_artindex.py`.
