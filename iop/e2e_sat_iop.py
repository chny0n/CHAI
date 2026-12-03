"""
SegmentAnyTooth (SAT; Nguyen et al. 2025) on IOP-Compass, END-TO-END with its PUBLISHED weights, no
retraining (same protocol as the IOP-Compass benchmark paper, user decision 2026-11-26 "A").

SAT numbers teeth in its view-specific YOLO11-nano detector (class = FDI); Light HQ-SAM only refines the
masks of those boxes and does not change any label. The numbering evaluation therefore needs only the
YOLO11 stage, run exactly as segmentanytooth.predict does (default ultralytics predict settings, no
post-processing of duplicate labels). --sam additionally replaces each box by the bounding box of its
SAM mask (needs segment-anything-hq); default off.

View: SAT takes the view as an input (IOP-Compass used a separate view classifier); the GT jaw is given
here, which can only favour SAT (our parabola jaw is 99.4 % correct on GT centres).

Caveat for the paper: in IOP-Compass the labels of the ~700 patients outside the original test union were
corrected from SAT's own proposals, so SAT scores on those patients may be optimistic.

Weights: comparison/sat_repo/weight/segmentanytooth_yolo11_{upper,lower}.pt (+ _vit_tiny.pt for --sam),
obtained by signing the SegmentAnyTooth Non-Commercial License (see comparison/sat_repo/README.md).
Output: iop/results/e2e_sat_fold{k}.json (record format of iop/e2e_common.py; per fold = that fold's
test patients, so it is analysed together with the other models by iop/analyze_e2e_iop.py)
Usage:  .venv/Scripts/python.exe -u iop/e2e_sat_iop.py [--retrained] [--sam]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
SAT = ROOT / "comparison" / "sat_repo"
WEIGHTS = SAT / "weight"
sys.path.insert(0, str(IOP_DIR))
from e2e_common import DET, gt_index, record, save  # noqa: E402
from prepare_iop_detection_data import split_patients  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", action="store_true")
    ap.add_argument("--retrained", action="store_true", help="per-fold IOP re-trained weights (iop/runs_sat), output e2e_sat_iop")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from ultralytics import YOLO
    yolo = None if args.retrained else {v: YOLO(str(WEIGHTS / f"segmentanytooth_yolo11_{v}.pt")) for v in ("upper", "lower")}
    sam = None
    if args.sam:
        sys.path.insert(0, str(SAT))
        from sam import sam_load, sam_predict
        sam = sam_load(str(WEIGHTS / "segmentanytooth_vit_tiny.pt"))
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    name = ("sat_iop" if args.retrained else "sat") + ("_sam" if args.sam else "")
    for k in args.folds:
        _, _, te = split_patients(rows, k)
        keys = [key for key in gt if key.split("|")[0] in te][: args.limit]
        if args.retrained:
            yolo = {v: YOLO(str(IOP_DIR / "runs_sat" / f"{v}_fold{k}" / "weights" / "best.pt")) for v in ("upper", "lower")}
        recs = {}
        for key in keys:
            v = gt[key]; jaw = key.split("|")[1]
            fdis = [int(x) for x in v["boxes"]]; gt_boxes = [v["boxes"][str(x)] for x in fdis]
            img = cv2.imread(str(DET / v["file"]))
            r = yolo[jaw].predict(img, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                recs[key] = record(fdis, gt_boxes, [], [], [], None); continue
            boxes = r.boxes.xyxy.cpu().numpy()
            final = [int(r.names[int(c)][-2:]) for c in r.boxes.cls.cpu().numpy()]
            conf = r.boxes.conf.cpu().numpy()
            if sam is not None:
                masks = sam_predict(sam=sam, boxes_xyxy=boxes, image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), batch_size=10)
                for i, m in enumerate(masks):
                    ys, xs = np.nonzero(m)
                    if len(xs):
                        boxes[i] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            pj = "upper" if sum(f // 10 in (1, 2) for f in final) >= len(final) / 2 else "lower"
            recs[key] = record(fdis, gt_boxes, boxes, final, conf, pj)
        acc = np.mean([g == q for r_ in recs.values() for g, q in zip(r_["gt"], r_["pred"])]) * 100
        em = np.mean([r_["gt"] == r_["pred"] for r_ in recs.values()]) * 100
        print(f"[e2e {name} fold{k}] {len(recs)} arches, tooth acc {acc:.2f}, EM {em:.2f}", flush=True)
        if not args.limit:
            save(name, k, recs)


if __name__ == "__main__":
    main()
