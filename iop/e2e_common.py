"""
Torch-free helpers shared by the IOP-Compass END-TO-END evaluations (decided 2026-11-26: the new
Table I compares the three full pipelines, photo in -> FDI numbers out).

Common per-arch record, saved as iop/results/e2e_{model}_fold{k}.json  {"Patient_n|jaw": record}:
  gt        list of the arch's GT FDI numbers (gt_index order)
  pred      predicted FDI for each GT tooth (0 = no detection matched with IoU >= 0.5)
  final_all final FDI of EVERY detection (incl. false positives) -> duplicate rate of the output
  n_fp      detections not matched to any GT tooth
  conf      arch-level confidence = min over detections of the probability/score of its final label
  pred_jaw  jaw inferred by the pipeline itself (None if nothing detected)
Scoring rule (same for all models): per GT tooth; a missed GT tooth counts as wrong; false
positives are reported separately and do not enter accuracy.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IOP_DIR = Path(__file__).resolve().parent
RES = IOP_DIR / "results"
DET = IOP_DIR / "det_data"
IOU_MATCH = 0.5
FDI32 = [q * 10 + d for q in (1, 2, 3, 4) for d in range(1, 9)]
FDI_TO_IDX = {n: i for i, n in enumerate(FDI32)}
QUADS = {"upper": (1, 2), "lower": (3, 4)}


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def match(det_boxes, gt_boxes):
    """Same rule as comparison/ghorbani/evaluate.match_detections_to_gt: IoU-maximizing Hungarian,
    kept if IoU >= 0.5. Returns {gt_idx: det_idx}."""
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return {}
    iou = iou_matrix(det_boxes, gt_boxes)
    r, c = linear_sum_assignment(-iou)
    return {int(g): int(d) for d, g in zip(r, c) if iou[d, g] >= IOU_MATCH}


def cap_detections(conf, n=16):
    """Proposed pipeline, added 2026-11-28 (user decision): an arch has at most 16 positions, so when the
    detector returns more than 16 detections only the 16 with the highest detection confidence are kept
    (original order preserved) before numbering; the rest are discarded from the output. Parameter-free
    (16 = number of position classes), not tuned. Applied after the jaw classification."""
    conf = np.asarray(conf, float)
    if len(conf) <= n:
        return np.arange(len(conf))
    return np.sort(np.argsort(-conf, kind="stable")[:n])


def gt_index():
    return json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))


def record(gt_fdis, gt_boxes, det_boxes, det_final, det_conf, pred_jaw):
    dog = match(det_boxes, gt_boxes)
    pred = [int(det_final[dog[g]]) if g in dog else 0 for g in range(len(gt_fdis))]
    return {"gt": [int(f) for f in gt_fdis], "pred": pred, "final_all": [int(x) for x in det_final],
            "n_fp": int(len(det_boxes) - len(dog)), "conf": float(np.min(det_conf)) if len(det_conf) else 0.0,
            "pred_jaw": pred_jaw}


def save(model, k, recs):
    RES.mkdir(exist_ok=True)
    (RES / f"e2e_{model}_fold{k}.json").write_text(json.dumps(recs), encoding="utf-8")


# ---- Ghorbani post-processing (copy of iop/ghorbani_iop_kfold.resolve, kept torch-free) ----
def greedy_unique(sub, n_digits=8):
    n = sub.shape[0]
    out = sub.argmax(1).copy()
    if n <= 1 or n > n_digits or len(set(out.tolist())) == n:
        return out
    taken = set()
    for i in sorted(range(n), key=lambda i: -sub[i].max()):
        for d in np.argsort(-sub[i]):
            if d not in taken:
                out[i] = d; taken.add(int(d)); break
    return out


def ghorbani_resolve(det_boxes, det_probs, jaw):
    n = len(det_boxes)
    final = np.zeros(n, dtype=int)
    if n == 0:
        return final
    vq = QUADS[jaw]
    qcls = np.array([c // 10 for c in FDI32])
    masked = np.where(np.isin(qcls, vq)[None, :], det_probs, -np.inf)
    top_q = np.array(FDI32)[masked.argmax(1)] // 10
    xc = np.array([(b[0] + b[2]) / 2 for b in det_boxes])
    side = (xc >= np.median(xc)).astype(int)
    for s in (0, 1):
        idx = np.where(side == s)[0]
        if len(idx) == 0:
            continue
        counts = {q: int((top_q[idx] == q).sum()) for q in vq}
        q = max(counts, key=counts.get)
        if counts[q] == 0:
            q = min(vq) if s == 0 else max(vq)
        sub = det_probs[idx][:, [FDI_TO_IDX[q * 10 + d] for d in range(1, 9)]]
        final[idx] = q * 10 + greedy_unique(sub) + 1
    return final


def ghorbani_infer_jaw(det_probs):
    """End-to-end: the jaw is not given; take the majority jaw of the classifier's top-1 FDI classes."""
    top = np.array(FDI32)[np.asarray(det_probs).argmax(1)] // 10
    return "upper" if (np.isin(top, (1, 2))).sum() >= (np.isin(top, (3, 4))).sum() else "lower"
