"""
Yoon et al. with class-agnostic NMS (2026-12-02, user decision: the paper evaluates Yoon this way everywhere).
Sibling of e2e_aihub_iop.YoonDet / yoon_iop_kfold.py (not edited).

Yoon's Cascade R-CNN predicts the 32 FDI classes directly; its published pipeline has no step that removes
detections of DIFFERENT classes on the same tooth, so a tooth often carries several boxes. Since the end-to-end
scoring matches detections to ground-truth teeth by IoU alone, such overlaps can pick a lower-scored box with a
wrong number. Here, after the score threshold of 0.25, overlapping detections are reduced by class-agnostic NMS
(IoU > 0.5, the matching threshold; the highest-scored box is kept). Everything else is unchanged.

Registers the pipeline "yoon_nms" into e2e_aihub_iop.PIPES, so every script that takes --pipeline works through
this module's "run" entry (AIHub e2e, robustness, timing):
  .venv/Scripts/python.exe -u iop/yoon_nms_iop.py run e2e_aihub_iop --pipeline yoon_nms
  .venv/Scripts/python.exe -u iop/yoon_nms_iop.py run robustness_iop --pipeline yoon_nms
IOP-Compass test folds (same keys/scoring as the other e2e records):
  .venv/Scripts/python.exe -u iop/yoon_nms_iop.py iop [--folds ..] [--limit N]   -> results/e2e_yoon_nms_fold{k}.json
"""
import importlib
import sys
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import e2e_aihub_iop as A  # noqa: E402
from e2e_common import RES, DET, gt_index, record, save  # noqa: E402

NMS_IOU = 0.5


def class_agnostic_nms(boxes, scores, iou=NMS_IOU):
    """indices kept (highest score first), plain numpy"""
    boxes = np.asarray(boxes, float); scores = np.asarray(scores, float)
    order = np.argsort(-scores); keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]; keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][o <= iou]
    return sorted(keep)


class YoonNMS(A.YoonDet):
    names = ("",)

    def __call__(self, img, fdis, gt_boxes, view=None):
        res = self.infer(self.model, img).pred_instances
        keep = (res.scores >= 0.25).cpu().numpy()
        boxes = res.bboxes.cpu().numpy()[keep]; labels = res.labels.cpu().numpy()[keep]; scores = res.scores.cpu().numpy()[keep]
        if len(boxes):
            k = class_agnostic_nms(boxes, scores)
            boxes, labels, scores = boxes[k], labels[k], scores[k]
        final = [int(A.FDI32[int(c)]) for c in labels]
        pj = ("upper" if sum(f // 10 in (1, 2) for f in final) >= len(final) / 2 else "lower") if final else None
        return [record(fdis, gt_boxes, boxes.tolist(), final, scores, pj)]


A.PIPES.update({"yoon_nms": YoonNMS})


def iop_e2e(folds, limit):
    import csv
    import cv2
    import torch
    from prepare_iop_detection_data import split_patients
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    for k in folds:
        if not limit and (RES / f"e2e_yoon_nms_fold{k}.json").exists():
            print(f"[e2e yoon_nms fold{k}] exists - skipped", flush=True); continue
        _, _, te = split_patients(rows, k)
        keys = [key for key in gt if key.split("|")[0] in te][:limit]
        pipe = YoonNMS(k, device); out = {}
        for key in keys:
            v = gt[key]; fdis = [int(x) for x in v["boxes"]]; gb = [v["boxes"][str(x)] for x in fdis]
            out[key] = pipe(cv2.imread(str(DET / v["file"])), fdis, gb, view=key.split("|")[1])[0]
        em = np.mean([r["gt"] == r["pred"] for r in out.values()])
        dup = np.mean([len(r["final_all"]) != len(set(r["final_all"])) for r in out.values()])
        print(f"[e2e yoon_nms fold{k}] {len(keys)} arches | EM {em * 100:.2f} | arches with a duplicated number {dup * 100:.2f}%", flush=True)
        if not limit:
            save("yoon_nms", k, out)


def main():
    import argparse
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        target = sys.argv[2]
        sys.argv = [target + ".py"] + sys.argv[3:]
        mod = importlib.import_module(target)
        if target == "timing_iop":
            orig = mod.modules
            mod.modules = lambda name, pipe: [pipe.model] if name == "yoon_nms" else orig(name, pipe)
        mod.main(); return
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["iop"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    iop_e2e(a.folds, a.limit)


if __name__ == "__main__":
    main()
