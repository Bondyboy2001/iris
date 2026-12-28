"""Checks each scan's label without RapidOCR survivorship bias.

Previously, any scan RapidOCR failed to read was dropped — which accidentally threw away the hardest real scans
(dark Xyz frames, faint foil, unusual promo codes) where a custom reader should beat RapidOCR. Instead, we only drop
a scan when:
- RapidOCR reads a *different* card-number string with high confidence (>= 0.85) that does not match the label (likely
  a mislabelled or wrong-region scan), OR
- the number band has almost zero high-frequency edge detail (pre-set-code OCG prints with no number printed at all).

    uv run python tools/numread/clean.py ~/iris-train/numread
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.cardread import NumberIndex, best_number, number_reads
from data import band

_ocr = None


def check(args: tuple[np.ndarray, str]) -> bool:
    global _ocr
    if _ocr is None:
        from app.cardread import RapidOcr

        _ocr = RapidOcr()
    region, label = args
    img = band(region)  # (H, W, 3) RGB or (H, W) grey
    if img.ndim == 2:
        rgb = np.repeat(img[:, :, None], 3, axis=2)
        gray = img
    else:
        rgb = img
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    h = rgb.shape[0]
    lines = [rgb[top:top + h // 3] for top in (h // 4, h // 3, 2 * h // 5)]
    reads = number_reads(_ocr.read_lines(lines))
    idx = NumberIndex([label])
    if best_number(reads, idx) is not None:
        return True
    # Reject only when RapidOCR confidently reads a conflicting card number, or the band is blank (pre-set-code).
    if any(conf >= 0.85 and best_number([(txt, conf)], idx) is None for txt, conf in reads):
        return False
    mid = gray[h // 4:3 * h // 4, gray.shape[1] // 6:]
    return float(cv2.Laplacian(mid, cv2.CV_32F).var()) >= 25.0


def main(cache: Path, workers: int = 8) -> None:
    labels = json.loads((cache / "scan_labels.json").read_text())
    regions = np.load(cache / "scan_regions.npy", mmap_mode="r")
    with Pool(workers) as pool:
        ok = pool.map(check, ((np.asarray(regions[i]), labels[i]) for i in range(len(labels))), chunksize=16)
    (cache / "scan_ok.json").write_text(json.dumps(ok))
    print(f"{sum(ok)} of {len(ok)} scans kept (conflicting/blank dropped)", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
