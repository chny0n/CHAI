"""
[A-1 retrain, 2026-11-30] Sibling of yolo_seg_iop_kfold.py with the Ultralytics DEFAULT training augmentation:
rect=False (so mosaic / random scale-translate are active) and close_mosaic left at its default (10).
Everything else unchanged (yolov8n-seg.pt, imgsz 640, batch 8, epochs 1000, patience 20, same folds/val patients).
Motivation: the original detector (rect=True, close_mosaic 0 -> mosaic off) detected only 44% of teeth under
Gaussian noise sigma 15 in robustness_iop.py. Checkpoint selection on validation patients only (Ultralytics fitness).
Outputs: iop/runs_yolo_seg_aug/fold{k}, iop/results/yolo_seg_aug_fold{k}.json, yolo_seg_aug_preds_fold{k}.pkl,
         iop/results/yolo_seg_aug_detcount_fold{k}.json (detected/GT teeth and zero-detection arches on the
         perturbed TEST photos for old and new detector; inference only, nothing is selected with it).
Usage: .venv/Scripts/python.exe -u iop/yolo_seg_aug_iop_kfold.py --folds 0 1 2 3 4
--- original docstring ---
Stage (i) of the proposed pipeline on IOP-Compass: single-class YOLOv8-seg tooth segmentation, trained per
fold on the same 5 patient-level folds / validation patients as iop/train_iop_kfold.py. Training settings
are those of YOLO/train.py (yolov8n-seg.pt, imgsz 640, rect, batch 8, patience 20, close_mosaic 0, workers 0).

Data (built once, no extra image space): iop/seg_data/images/*.png = hard links to iop/det_data/images,
iop/seg_data/labels/*.txt = YOLO-seg polygons from the GT contours, iop/seg_data/fold{k}/{train,val,test}.txt.

Per fold k:
  1. train -> iop/runs_yolo_seg/fold{k}/weights/best.pt (resumable, done.txt marker)
  2. val on the fold-k TEST patients -> box/mask mAP50, mAP50-95
  3. predict on the test images -> parabola-fit jaw classification on predicted mask centroids
     (paper Sec. Preprocessing), predictions saved for later end-to-end evaluation
Outputs: iop/results/yolo_seg_fold{k}.json, iop/results/yolo_seg_preds_fold{k}.pkl

Usage:
    .venv/Scripts/python.exe -u iop/yolo_seg_iop_kfold.py --folds 0 1 2 3 4
"""
import argparse
import csv
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.insert(0, str(IOP_DIR))
from data_paths import IMAGE_BASE as DATA_ROOT  # noqa: E402  (base of features_iop.csv image_path)
DET = IOP_DIR / "det_data"
SEG = IOP_DIR / "seg_data"
RUNS = IOP_DIR / "runs_yolo_seg_aug"
RES = IOP_DIR / "results"
sys.path.insert(0, str(IOP_DIR))
from prepare_iop_detection_data import split_patients  # noqa: E402
from evaluate_iop_jaw_parabola import classify  # noqa: E402


def build_data(rows):
    (SEG / "images").mkdir(parents=True, exist_ok=True); (SEG / "labels").mkdir(parents=True, exist_ok=True)
    arches = defaultdict(list)
    for r in rows:
        arches[(r["patient_id"], r["jaw"])].append(r)
    for (pid, jaw), rs in arches.items():
        name = f"{pid}_{jaw}"
        dst = SEG / "images" / f"{name}.png"
        if not dst.exists():
            os.link(DET / "images" / f"{name}.png", dst)
        lab = SEG / "labels" / f"{name}.txt"
        if lab.exists():
            continue
        src = DATA_ROOT / rs[0]["image_path"]
        w, h = int(rs[0]["img_w"]), int(rs[0]["img_h"])
        js = json.load(open(str(src)[:-4] + ".json", encoding="utf-8"))
        lines = ["0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in t["contour"]) for t in js["teeth"]]
        lab.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k in range(5):
        tr, va, te = split_patients(rows, k)
        fd = SEG / f"fold{k}"; fd.mkdir(exist_ok=True)
        for nm, ps in (("train", tr), ("val", va), ("test", te)):
            (fd / f"{nm}.txt").write_text("\n".join((SEG / "images" / f"{p}_{j}.png").as_posix()
                                                    for p, j in sorted(arches) if p in ps) + "\n", encoding="utf-8")
        (fd / "data.yaml").write_text(f"path: {fd.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
                                      "nc: 1\nnames: ['teeth']\n", encoding="utf-8")


def train(k):
    from ultralytics import YOLO
    rd = RUNS / f"fold{k}"
    if (rd / "done.txt").exists():
        return rd / "weights" / "best.pt"
    last = rd / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(ROOT / "YOLO" / "yolov8n-seg.pt")).train(
            data=str(SEG / f"fold{k}" / "data.yaml"), epochs=1000, patience=20, imgsz=640, batch=8,
            device=0, project=str(RUNS), name=f"fold{k}", exist_ok=True, workers=0)
    (rd / "done.txt").write_text("done\n", encoding="utf-8")
    return rd / "weights" / "best.pt"


def evaluate(k, best, rows):
    out = RES / f"yolo_seg_aug_fold{k}.json"
    if out.exists():
        return
    from ultralytics import YOLO
    model = YOLO(str(best))
    m = model.val(data=str(SEG / f"fold{k}" / "data.yaml"), split="test", imgsz=640, rect=True, batch=8,
                  device=0, workers=0, project=str(RUNS), name=f"fold{k}_test", exist_ok=True, plots=False)
    metrics = {"box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
               "mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map),
               "box_p": float(m.box.mp), "box_r": float(m.box.mr)}
    _, _, te = split_patients(rows, k)
    jaws = sorted({(r["patient_id"], r["jaw"]) for r in rows if r["patient_id"] in te})
    preds, jaw_ok, n_inst = {}, [], 0
    for pid, jaw in jaws:
        r = model.predict(str(SEG / "images" / f"{pid}_{jaw}.png"), imgsz=640, device=0, verbose=False, retina_masks=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        conf = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        polys = [p.astype(np.float32) for p in r.masks.xy] if r.masks is not None else []
        cents = [p.mean(0) if len(p) else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                 for p, b in zip(polys, boxes)] if polys else []
        pred_jaw = classify([c[0] for c in cents], [c[1] for c in cents]) if cents else None
        jaw_ok.append(pred_jaw == jaw); n_inst += len(boxes)
        preds[f"{pid}|{jaw}"] = {"boxes": boxes.astype(np.float32), "conf": conf.astype(np.float32),
                                 "polys": polys, "pred_jaw": pred_jaw}
    metrics.update({"jaw_acc_pred_masks": float(np.mean(jaw_ok)), "n_test_images": len(jaws),
                    "n_pred_instances": int(n_inst)})
    RES.mkdir(exist_ok=True)
    with open(RES / f"yolo_seg_aug_preds_fold{k}.pkl", "wb") as fh:
        pickle.dump(preds, fh)
    out.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"[IOP yolo-seg-aug fold{k}] " + "  ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}"
                                                 for a, b in metrics.items()), flush=True)


def detcount(k, rows):
    """Detected / GT teeth under the robustness_iop.py perturbations, old vs new fold-k detector."""
    out = RES / f"yolo_seg_aug_detcount_fold{k}.json"
    if out.exists():
        return
    import cv2
    from ultralytics import YOLO
    from e2e_common import gt_index
    from robustness_iop import perturb
    gt = gt_index()
    _, _, te = split_patients(rows, k)
    keys = [key for key in gt if key.split("|")[0] in te]
    models = {"old": YOLO(str(IOP_DIR / "runs_yolo_seg" / f"fold{k}" / "weights" / "best.pt")),
              "new": YOLO(str(RUNS / f"fold{k}" / "weights" / "best.pt"))}
    perts = ("clean", "noise", "jpeg", "blur", "lowres", "dark")
    res = {m: {p: {"n_gt": 0, "n_det": 0, "zero_det": 0} for p in perts} for m in models}
    for key in keys:
        v = gt[key]
        img = cv2.imread(str(DET / v["file"]))
        for p in perts:
            x = perturb(img, p, key)
            for m, model in models.items():
                r = model.predict(x, imgsz=640, device=0, verbose=False, retina_masks=False)[0]
                d = res[m][p]
                d["n_gt"] += len(v["boxes"]); d["n_det"] += len(r.boxes); d["zero_det"] += int(len(r.boxes) == 0)
    for m in models:
        for d in res[m].values():
            d["det_ratio"] = d["n_det"] / max(d["n_gt"], 1)
    res["n_arches"] = len(keys)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[detcount fold{k}] " + "  ".join(f"{m}/{p} {res[m][p]['det_ratio']:.3f} z{res[m][p]['zero_det']}"
                                            for m in models for p in perts), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--build_only", action="store_true")
    args = ap.parse_args()
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    build_data(rows)
    if args.build_only:
        print("seg data built:", SEG); return
    for k in args.folds:
        print(f"\n=== IOP yolo-seg fold {k} ===", flush=True)
        evaluate(k, train(k), rows)
        detcount(k, rows)
    vals = [json.loads((RES / f"yolo_seg_aug_fold{k}.json").read_text()) for k in range(5)
            if (RES / f"yolo_seg_aug_fold{k}.json").exists()]
    if vals:
        print("mean over folds:", {key: round(float(np.mean([v[key] for v in vals])), 4) for key in vals[0]})


if __name__ == "__main__":
    main()
