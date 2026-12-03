"""
Speed / cost of the three END-TO-END pipelines (reported for information only, user 2026-11-26).
Fold-0 models of iop/e2e_aihub_iop.py, run on the first N fold-0 test photographs of IOP-Compass
(image already decoded in memory; detection + jaw + numbering + post-processing timed together,
CUDA synchronized), after a warm-up. Also reports parameter counts and peak GPU memory.

Output: iop/results/timing.json
Usage:  .venv/Scripts/python.exe -u iop/timing_iop.py [--pipelines proposed ghorbani yoon] [--n 200]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
from e2e_common import RES, DET, gt_index  # noqa: E402
from prepare_iop_detection_data import split_patients  # noqa: E402
import e2e_aihub_iop as A  # noqa: E402

WARMUP = 10


def modules(name, pipe):
    return {"proposed": lambda: [pipe.seg.model, pipe.model], "ghorbani": lambda: [pipe.det.model, pipe.cls],
            "yoon": lambda: [pipe.model], "sat": lambda: [pipe.yolo["upper"].model], "sat_iop": lambda: [pipe.yolo["upper"].model],
            "archctx": lambda: [pipe.seg.model, pipe.model]}[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", nargs="+", default=["proposed", "ghorbani", "yoon"], choices=list(A.PIPES))
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    device = torch.device("cuda")
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    _, _, te = split_patients(rows, 0)
    gt = gt_index()
    keys = [key for key in gt if key.split("|")[0] in te][: args.n + WARMUP]
    data = []
    for key in keys:
        v = gt[key]; fdis = [int(x) for x in v["boxes"]]
        data.append((cv2.imread(str(DET / v["file"])), fdis, [v["boxes"][str(x)] for x in fdis], key.split("|")[1]))
    out = json.loads((RES / "timing.json").read_text()) if (RES / "timing.json").exists() else {}
    for name in args.pipelines:
        pipe = A.PIPES[name](0, device)
        params = int(sum(q.numel() for m in modules(name, pipe) for q in m.parameters()))
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i, (img, fdis, boxes, jaw) in enumerate(data):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pipe(img, fdis, boxes, view=jaw)
            torch.cuda.synchronize()
            if i >= WARMUP:
                times.append(time.perf_counter() - t0)
        ms = np.array(times) * 1000
        out[name] = {"n_images": len(times), "ms_mean": float(ms.mean()), "ms_std": float(ms.std(ddof=1)),
                     "ms_median": float(np.median(ms)), "params_M": params / 1e6,
                     "peak_gpu_MB": torch.cuda.max_memory_allocated() / 2 ** 20}
        print(name, {a: round(b, 2) for a, b in out[name].items()}, flush=True)
        del pipe; torch.cuda.empty_cache()
    (RES / "timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
