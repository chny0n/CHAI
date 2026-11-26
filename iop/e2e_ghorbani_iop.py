"""
END-TO-END Ghorbani et al. on IOP-Compass, recomputed on CPU from the saved detector boxes and
32-class classifier probabilities (iop/results/ghorbani_detprobs_fold{k}.pkl, written by
iop/ghorbani_iop_kfold.py). The only change from that script's evaluation: the jaw is no longer taken
from the GT but inferred from the photograph. Ghorbani et al. use a separate jaw classification step
but do not describe it, so by default (--jaw parabola, user decision 2026-11-26) the SAME parabola fit
as the proposed pipeline is applied to the centers of Ghorbani's own detector boxes (no masks).
--jaw vote (majority jaw of the classifier's top-1 classes) is kept for the reviewer response only.

Output: iop/results/e2e_ghorbani_fold{k}.json   (--jaw vote: e2e_ghorbani_vote_fold{k}.json)
Usage:  .venv/Scripts/python.exe iop/e2e_ghorbani_iop.py [--jaw parabola|vote]
"""
import argparse
import pickle

import numpy as np

from e2e_common import RES, gt_index, record, save, ghorbani_resolve, ghorbani_infer_jaw, FDI_TO_IDX
from evaluate_iop_jaw_parabola import classify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jaw", choices=["parabola", "vote"], default="parabola")
    args = ap.parse_args()
    name = "ghorbani" if args.jaw == "parabola" else "ghorbani_vote"
    gt = gt_index()
    for k in range(5):
        pk = RES / f"ghorbani_detprobs_fold{k}.pkl"
        if not pk.exists():
            continue
        with open(pk, "rb") as fh:
            dp = pickle.load(fh)
        recs, jaw_ok = {}, []
        for key, (boxes, probs, _dog, fdis) in dp.items():
            v = gt[key]; jaw = key.split("|")[1]
            gt_boxes = [v["boxes"][str(f)] for f in fdis]
            if len(boxes) == 0:
                recs[key] = record(fdis, gt_boxes, [], [], [], None); jaw_ok.append(False); continue
            probs = np.asarray(probs)
            if args.jaw == "parabola":
                pj = classify([(b[0] + b[2]) / 2 for b in boxes], [(b[1] + b[3]) / 2 for b in boxes])
                pj = pj or ghorbani_infer_jaw(probs)  # < 3 detections: parabola undefined
            else:
                pj = ghorbani_infer_jaw(probs)
            final = ghorbani_resolve(boxes, probs, pj)
            conf = [probs[i, FDI_TO_IDX[int(f)]] for i, f in enumerate(final)]
            recs[key] = record(fdis, gt_boxes, boxes, final, conf, pj); jaw_ok.append(pj == jaw)
        save(name, k, recs)
        print(f"[e2e {name} fold{k}] {len(recs)} arches, inferred-jaw acc {np.mean(jaw_ok) * 100:.2f}%")


if __name__ == "__main__":
    main()
