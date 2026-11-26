"""
Parabola-fit jaw classification (paper Sec. Preprocessing: fit y = a x^2 + b x + c to the tooth centroids,
upper if a > 0, lower otherwise; image y grows downward) evaluated on IOP-Compass.

Uses the GT tooth contours' centroids (bbox centers from iop/csv/features_iop.csv), i.e. the jaw step
in isolation from detection. Optionally (--det_dir) uses YOLOv8-seg predicted masks later.
Torch-free.

Usage:
    .venv/Scripts/python.exe iop/evaluate_iop_jaw_parabola.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent


def classify(xs, ys):
    if len(xs) < 3:
        return None
    a = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)[0]
    return "upper" if a > 0 else "lower"


def main():
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    arches = defaultdict(list)
    for r in rows:
        arches[(r["patient_id"], r["jaw"], int(r["fold"]))].append(r)
    per_fold = defaultdict(lambda: [0, 0]); wrong = []
    conf = defaultdict(int)
    for (pid, jaw, k), rs in arches.items():
        xs = [(float(r["x1"]) + float(r["x2"])) / 2 for r in rs]
        # features_iop.csv stores normalized coords with the lower jaw Y-flipped (CHAI convention);
        # undo the flip to get the image's own y (the jaw is unknown at this stage of the pipeline)
        ys = [(float(r["y1"]) + float(r["y2"])) / 2 for r in rs]
        if jaw == "lower":
            ys = [1.0 - y for y in ys]
        pred = classify(xs, ys)
        ok = pred == jaw
        per_fold[k][0] += ok; per_fold[k][1] += 1
        conf[(jaw, pred)] += 1
        if not ok:
            wrong.append(f"{pid}|{jaw}")
    accs = [c / n for c, n in (per_fold[k] for k in sorted(per_fold))]
    tot = sum(c for c, _ in per_fold.values()); n = sum(n for _, n in per_fold.values())
    print(f"parabola jaw classification on GT centroids: {tot}/{n} = {tot / n * 100:.2f}%  "
          f"(per fold mean {np.mean(accs) * 100:.2f} +/- {np.std(accs, ddof=1) * 100:.2f})")
    print("confusion (true, pred):", dict(conf))
    print("misclassified:", wrong[:30])
    (IOP_DIR / "results").mkdir(exist_ok=True)
    (IOP_DIR / "results" / "jaw_parabola_gt.json").write_text(json.dumps(
        {"acc": tot / n, "per_fold": accs, "confusion": {f"{a}->{b}": v for (a, b), v in conf.items()},
         "misclassified": wrong}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
