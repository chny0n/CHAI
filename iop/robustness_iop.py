"""
Extra comparison 4 (user 2026-11-26): robustness of the three END-TO-END pipelines to photographic
changes, inference only. Each fold-k test photograph of IOP-Compass is perturbed and passed through the
fold-k pipeline of iop/e2e_aihub_iop.py (same detector, jaw inference, numbering and scoring as the
clean end-to-end evaluation; proposed = anatomically ordered decoder only). GT boxes are unchanged,
so only photometric changes are used (no geometric ones).

Perturbations (deterministic; noise seeded per image):
  clean        none (sanity check: should reproduce e2e_{pipeline}_fold{k})
  dark, bright brightness x0.6 / x1.4
  lowcontrast  contrast x0.6 around the image mean
  warm         colour cast: R x1.15, B x0.8
  blur         Gaussian blur, sigma = 0.3 % of the long side
  noise        additive Gaussian noise, sigma 15 (8-bit)
  jpeg         JPEG quality 20
  lowres       downscale to 25 % and back up (bilinear)

Output: iop/results/e2e_robust_{pipeline}_{perturbation}_fold{k}.json  (analyse with
        iop/analyze_e2e_iop.py --models robust_proposed_blur ...)
Usage:  .venv/Scripts/python.exe -u iop/robustness_iop.py --pipeline proposed [--perts blur jpeg] [--folds 0 1 2 3 4]
"""
import argparse
import csv
import zlib
import sys
from pathlib import Path

import cv2
import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
from e2e_common import RES, DET, gt_index, save  # noqa: E402
from prepare_iop_detection_data import split_patients  # noqa: E402
import e2e_aihub_iop as A  # noqa: E402


def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def perturb(img, name, key):
    f = img.astype(np.float32)
    if name == "clean":
        return img
    if name == "dark":
        return _clip(f * 0.6)
    if name == "bright":
        return _clip(f * 1.4)
    if name == "lowcontrast":
        return _clip((f - f.mean()) * 0.6 + f.mean())
    if name == "warm":
        return _clip(f * np.array([0.8, 1.0, 1.15], np.float32))  # BGR
    if name == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=0.003 * max(img.shape[:2]))
    if name == "noise":
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        return _clip(f + rng.normal(0, 15, img.shape))
    if name == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], cv2.IMREAD_COLOR)
    if name == "lowres":
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(name)


PERTS = ("clean", "dark", "bright", "lowcontrast", "warm", "blur", "noise", "jpeg", "lowres")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=list(A.PIPES), required=True)
    ap.add_argument("--perts", nargs="+", default=list(PERTS), choices=PERTS)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N arches, output not saved")
    args = ap.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    for k in args.folds:
        _, _, te = split_patients(rows, k)
        keys = [key for key in gt if key.split("|")[0] in te][: args.limit]
        todo = [p for p in args.perts if args.limit or not (RES / f"e2e_robust_{args.pipeline}_{p}_fold{k}.json").exists()]
        if not todo:
            continue
        pipe = A.PIPES[args.pipeline](k, device)
        outs = {p: {} for p in todo}
        for key in keys:
            v = gt[key]
            fdis = [int(x) for x in v["boxes"]]; gt_boxes = [v["boxes"][str(x)] for x in fdis]
            img = cv2.imread(str(DET / v["file"]))
            for p in todo:
                outs[p][key] = pipe(perturb(img, p, key), fdis, gt_boxes, view=key.split("|")[1])[0]
        for p in todo:
            acc = np.mean([g == q for r in outs[p].values() for g, q in zip(r["gt"], r["pred"])]) * 100
            print(f"[robust {args.pipeline} {p} fold{k}] {len(outs[p])} arches, tooth acc {acc:.2f}", flush=True)
            if not args.limit:
                save(f"robust_{args.pipeline}_{p}", k, outs[p])


if __name__ == "__main__":
    main()
