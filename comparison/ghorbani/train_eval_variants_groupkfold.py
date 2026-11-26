"""
Ghorbani Stage-2 classifier variants under GroupKFold (2026-11-26), for the queued experiments:

  --mode full          : no training; re-evaluates the existing full-data fold classifiers
                         (model_cv/fold{k}/classify_best.pth) only to save their raw per-detection
                         probabilities (needed by the simulated-missing analysis, B1).
  --mode lowdata       : trains on the SAME group subset the proposed low-data runs use
                         (ResNet/results_cv/lowdata/subset_p{pct}_fold{k}.json), todo 11-d.
  --mode complete_only : trains only on training-pool arches with all 12 teeth present (B2).

Training settings are train_classify_groupkfold.py's (128x128, Adam lr 1e-4, batch 64, fixed 40
epochs, best-by-val-acc checkpoint, full validation fold). Evaluation follows evaluate_groupkfold.py
exactly (shared pool detector, best-IoU matching to GT, Ghorbani's duplicate resolution), but the
detector pass over the test set is run once and cached (results_cv/variants/det_cache_test.pkl).

Outputs (results_cv/variants/):
  {tag}_fold{k}_per_jaw.pkl      same format as ghorbani_fold{k}_per_jaw.pkl
  {tag}_fold{k}_detprobs.pkl     {(jaw, image_name): (n_det, 24) softmax} for every test image
  model: model_cv_variants/{tag}/fold{k}/classify_best.pth
with tag = full | lowdata_p{pct:02d} | complete_only.

Usage:
    .venv/Scripts/python.exe comparison/ghorbani/train_eval_variants_groupkfold.py --mode full --folds 0 1 2 3 4 5 6 7 8 9
    .venv/Scripts/python.exe comparison/ghorbani/train_eval_variants_groupkfold.py --mode lowdata --fractions 0.01 0.05 0.10 0.25 --folds 0 1 2 3 4
    .venv/Scripts/python.exe comparison/ghorbani/train_eval_variants_groupkfold.py --mode complete_only --folds 0 1 2
"""
import argparse
import csv
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

GHORBANI_DIR = Path(__file__).resolve().parent
if str(GHORBANI_DIR) not in sys.path:
    sys.path.append(str(GHORBANI_DIR))
import evaluate_groupkfold as EG  # noqa: E402
from train_classify_groupkfold import GhorbaniToothDatasetCV, CSV_PATH  # noqa: E402
from train_classify import FDI_TO_IDX, IMG_SIZE, build_model, run_epoch  # noqa: E402
from torchvision import transforms  # noqa: E402

OUT_DIR = GHORBANI_DIR / "results_cv" / "variants"
MODEL_DIR = GHORBANI_DIR / "model_cv_variants"
LOWDATA_DIR = GHORBANI_DIR.parent.parent / "ResNet" / "results_cv" / "lowdata"

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def safe_save(obj, path):
    """Write to a temp file, then atomically replace (no truncated checkpoint on a full disk)."""
    import os
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def complete_arch_keys():
    counts = Counter()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cv_role"] == "pool":
                counts[(r["orig_split"], r["jaw"], r["image_name"])] += 1
    return {k for k, c in counts.items() if c == 12}


def train(tag, fold, row_filter, args, device):
    mdir = MODEL_DIR / tag / f"fold{fold}"
    mdir.mkdir(parents=True, exist_ok=True)
    best_path, ckpt_path, done = mdir / "classify_best.pth", mdir / "checkpoint.pth", mdir / "done.txt"
    if done.exists():
        return best_path
    train_ds = GhorbaniToothDatasetCV(lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) != fold and row_filter(r),
                                      train_transform)
    val_ds = GhorbaniToothDatasetCV(lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) == fold, EG.eval_transform)
    print(f"=== ghorbani {tag} fold {fold} | train crops {len(train_ds)} | val crops {len(val_ds)} ===", flush=True)
    kw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    tl = DataLoader(train_ds, batch_size=64, shuffle=True, **kw)
    vl = DataLoader(val_ds, batch_size=64, shuffle=False, **kw)
    torch.manual_seed(fold)
    model = build_model(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-4)
    best, start, hist = 0.0, 0, []
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, start, hist = c["best_acc"], c["epoch"] + 1, c["hist"]
    for ep in range(start, args.epochs):
        t0 = time.time()
        _, tr_acc, _ = run_epoch(model, tl, device, crit, opt, log_every=10**9, tag="Train")
        _, va_acc, _ = run_epoch(model, vl, device, crit, optimizer=None, log_every=10**9, tag="Val")
        hist.append(va_acc)
        if va_acc > best:
            best = va_acc
            safe_save(model.state_dict(), best_path)
        safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                    "best_acc": best, "hist": hist}, ckpt_path)
        print(f"[ghorbani {tag} fold{fold}] ep {ep + 1}/{args.epochs} train {tr_acc:.4f} val {va_acc:.4f} "
              f"(best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    done.write_text(json.dumps({"best_val_acc": best, "best_epoch": int(np.argmax(hist)) + 1}), encoding="utf-8")
    return best_path


def detection_cache(arches, device):
    """Detector pass over the test set, once: {(jaw, name): (det_boxes, det_of_gt, gt_fdi)}."""
    path = OUT_DIR / "det_cache_test.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    from ultralytics import YOLO
    det = YOLO(str(EG.DETECT_WEIGHTS))
    cache = {}
    t0 = time.time()
    for a, (jaw, name, rows) in enumerate(arches):
        split, stem = rows[0]["orig_split"], Path(name).stem
        gt = {fdi: box for fdi, box in EG.load_gt_teeth(EG.DATASET_DIR / split / "labels_json" / jaw / f"{stem}.json")}
        gt_fdi = [int(r["fdi_number"]) for r in rows]
        image = cv2.imread(str(EG.DATASET_DIR / split / "images" / jaw / name))
        res = det.predict(image, conf=EG.CONF_THRESHOLD, verbose=False, device=str(device))[0]
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        matched, _, _ = EG.match_detections_to_gt(boxes, [gt[f] for f in gt_fdi])
        cache[(jaw, name)] = (boxes, {g: d for d, g in matched}, gt_fdi)
        if (a + 1) % 1000 == 0:
            print(f"  det cache {a + 1}/{len(arches)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    return cache


def evaluate(tag, fold, weights, arches, cache, device):
    pj_path = OUT_DIR / f"{tag}_fold{fold}_per_jaw.pkl"
    if pj_path.exists():
        return
    model = build_model(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    per_jaw, detprobs = EG.empty_per_jaw(), {}
    for jaw, name, rows in arches:
        boxes, det_of_gt, gt_fdi = cache[(jaw, name)]
        image = cv2.imread(str(EG.DATASET_DIR / rows[0]["orig_split"] / "images" / jaw / name))
        probs = EG.crop_and_classify(image, boxes, model, device, EG.eval_transform)
        detprobs[(jaw, name)] = probs.astype(np.float32)
        final = EG.resolve_duplicates_for_image(boxes, probs, jaw)
        d = per_jaw[jaw]
        for gi, fdi in enumerate(gt_fdi):
            d["y_true"].append(fdi % 10 - 1); d["y_fdi_number"].append(fdi); d["y_image_name"].append(name)
            if gi in det_of_gt:
                di = det_of_gt[gi]
                pc = int(final[di]); dg = pc % 10 - 1
                d["y_pred"].append(dg); d["y_tens_pred"].append(pc // 10)
                cv = [0.0] * 6; cv[dg] = float(probs[di][FDI_TO_IDX[pc]]); d["prob"].append(cv)
            else:
                d["y_pred"].append(0); d["y_tens_pred"].append(0); d["prob"].append([0.0] * 6)
    for jaw in per_jaw:
        per_jaw[jaw]["n_teeth"] = len(per_jaw[jaw]["y_true"])
    with open(OUT_DIR / f"{tag}_fold{fold}_detprobs.pkl", "wb") as f:
        pickle.dump(detprobs, f)
    with open(pj_path, "wb") as f:
        pickle.dump(per_jaw, f)
    print(f"[ghorbani {tag} fold{fold}] evaluated -> {pj_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["full", "lowdata", "complete_only"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arches = EG.load_test_arches() if hasattr(EG, "load_test_arches") else None
    if arches is None:
        sys.path.append(str(GHORBANI_DIR.parent.parent / "ResNet"))
        import evaluate_chai_groupkfold as E
        arches = E.load_test_arches()
    cache = detection_cache(arches, device)

    if args.mode == "full":
        for k in args.folds:
            evaluate("full", k, EG.MODEL_CV_DIR / f"fold{k}" / "classify_best.pth", arches, cache, device)
    elif args.mode == "lowdata":
        for frac in args.fractions:
            pct = round(frac * 100)
            for k in args.folds:
                sub = LOWDATA_DIR / f"subset_p{pct:02d}_fold{k}.json"
                if not sub.exists():
                    raise SystemExit(f"{sub} missing - run ResNet/train_chai_lowdata_groupkfold.py first (it writes the shared subsets).")
                groups = set(json.loads(sub.read_text(encoding="utf-8"))["group_ids"])
                tag = f"lowdata_p{pct:02d}"
                w = train(tag, k, lambda r, g=groups: r["group_id"] in g, args, device)
                evaluate(tag, k, w, arches, cache, device)
    else:
        keep = complete_arch_keys()
        for k in args.folds:
            w = train("complete_only", k, lambda r: (r["orig_split"], r["jaw"], r["image_name"]) in keep, args, device)
            evaluate("complete_only", k, w, arches, cache, device)


if __name__ == "__main__":
    main()
