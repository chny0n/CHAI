"""
SAT training speed-up (2026-12-03), no change to what the network sees.
The SAT run spends most of its time decoding the full-size original photos (about 3500 x 2700 px PNG, ~12 MB) in the
single data-loading process (workers=0; more workers exceed the Windows commit limit). Ultralytics' BaseDataset.load_image
reads <image>.npy instead of the PNG when that file exists. This script writes, for every ORIGINAL photo in
iop/sat_data/images, the array that load_image would produce anyway: ultralytics.utils.patches.imread, then the long side
resized to 1024 with min(ceil(w0*r), 1024) x min(ceil(h0*r), 1024) and cv2.INTER_LINEAR (ultralytics 8.4.91 base.py
lines 258-261). At load time r is then 1, so no further resize happens and the pixels are identical.
Flipped copies are already stored at 1024 and are left as PNG. Each .npy is written to a temp file and renamed, so the
running trainer never reads a partial file. Originals (hard links to det_data) are only read.

Usage: .venv/Scripts/python.exe iop/sat_npy_cache_iop.py [--check 5]
"""
import argparse
import math
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics.utils.patches import imread

IMGSZ = 1024
IMG_DIR = Path(__file__).resolve().parent / "sat_data" / "images"


def resized(path):
    im = imread(str(path), flags=cv2.IMREAD_COLOR)
    h0, w0 = im.shape[:2]
    r = IMGSZ / max(h0, w0)
    if r != 1:
        w, h = min(math.ceil(w0 * r), IMGSZ), min(math.ceil(h0 * r), IMGSZ)
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=5, help="re-verify this many written files against a fresh resize")
    args = ap.parse_args()
    files = sorted(p for p in IMG_DIR.glob("*.png") if not p.stem.endswith("_flip"))
    done = 0
    for i, p in enumerate(files):
        npy = p.with_suffix(".npy")
        if npy.exists():
            continue
        im = resized(p)
        tmp = p.with_suffix(".npy.tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, im)
        os.replace(tmp, npy)
        done += 1
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    print(f"written {done}, total originals {len(files)}")
    for p in files[:: max(1, len(files) // args.check)][: args.check]:
        a, b = np.load(p.with_suffix(".npy")), resized(p)
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b), p
        assert max(a.shape[:2]) == IMGSZ, (p, a.shape)
    print(f"check OK on {args.check} files (identical to the Ultralytics resize, long side {IMGSZ})")


if __name__ == "__main__":
    main()
