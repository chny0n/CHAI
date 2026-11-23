"""
GroupKFold evaluation of the Ghorbani et al. reproduction - the Ghorbani rows of access.tex's
Tables I-III on the SAME held-out test set and with the SAME metric code as the Proposed CV rows
(ResNet/evaluate_chai_groupkfold.py), reported as mean +/- std over the 10 fold classifiers plus an
arch-level bootstrap 95% CI (same procedure as ResNet/bootstrap_chai_groupkfold.py).

Pipeline per test arch (cv_role=="test" in ResNet/csv/features_groupkfold.csv), as in evaluate.py:
  Stage 1  shared class-agnostic detector trained once on the CV pool (train_detect_pool.py,
           runs_cv/detect_pool/weights/best.pt - NOT the old runs/detect-4, which saw test arches)
  Stage 2  fold k's 24-class classifier (model_cv/fold{k}/classify_best.pth) on each detection's crop
  Post     Ghorbani's duplicate resolution (evaluate.resolve_duplicates_for_image)
  Scoring  detections matched to GT boxes by IoU>=0.5 Hungarian (evaluate.match_detections_to_gt);
           a GT tooth with no matched detection gets a guaranteed-wrong sentinel (tens 0), spurious
           detections are excluded - the disclosed convention of sec:eval_metrics.
The scored teeth are exactly the CSV's test rows (same 84,058 teeth as the Proposed rows); each
row's GT box comes from its own label JSON (dataset/{orig_split}/labels_json/{jaw}/{stem}.json).

Every test image is read and detected ONCE; all requested fold classifiers then run on the same
crops. Per-fold per_jaw dicts are pickled to comparison/ghorbani/results_cv/ghorbani_fold{k}_per_jaw.pkl
(--reuse re-aggregates without inference). Output: results_cv/ghorbani_groupkfold_tables.json.

Usage:
    .venv/Scripts/python.exe comparison/ghorbani/evaluate_groupkfold.py                 # all 10 folds
    .venv/Scripts/python.exe comparison/ghorbani/evaluate_groupkfold.py --reuse         # re-aggregate
    .venv/Scripts/python.exe comparison/ghorbani/evaluate_groupkfold.py --folds 0 --max_arches 20 --device cpu  # smoke test (nothing saved)
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms
from ultralytics import YOLO

GHORBANI_DIR = Path(__file__).resolve().parent
if str(GHORBANI_DIR) not in sys.path:
    sys.path.insert(0, str(GHORBANI_DIR))
from train_classify import PROJECT_ROOT, DATASET_DIR, IMG_SIZE, FDI_TO_IDX, build_model  # noqa: E402
from evaluate import (  # noqa: E402
    crop_and_classify, resolve_duplicates_for_image, match_detections_to_gt, load_gt_teeth, CONF_THRESHOLD,
)

RESNET_DIR = PROJECT_ROOT / "ResNet"
if str(RESNET_DIR) not in sys.path:
    sys.path.append(str(RESNET_DIR))
from evaluate_chai_groupkfold import (  # noqa: E402
    load_test_arches, load_complexity_all_splits, score_per_jaw, print_scores, aggregate,
    TOOTH_METRICS, RECOG_METRICS,
)
from bootstrap_chai_groupkfold import arch_stats, tooth_metrics_from, recog_metrics_from  # noqa: E402
from evaluate_chai_groupkfold import eval_metrics  # noqa: E402

DETECT_WEIGHTS = GHORBANI_DIR / "runs_cv" / "detect_pool" / "weights" / "best.pt"
MODEL_CV_DIR = GHORBANI_DIR / "model_cv"
RESULTS_DIR = GHORBANI_DIR / "results_cv"
PROPOSED_TABLES = RESNET_DIR / "results_cv" / "chai_groupkfold_tables.json"
TABLES = {"table1_missing": TOOTH_METRICS, "table2_missing_recognition": RECOG_METRICS,
          "table3_malocclusion": TOOTH_METRICS}

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def empty_per_jaw():
    return {jaw: {"y_true": [], "y_pred": [], "y_tens_pred": [], "prob": [],
                  "y_fdi_number": [], "y_image_name": []} for jaw in ("lower", "upper")}


def predict_all_folds(folds, arches, device):
    """One pass over the test images: detect once, classify with every fold's model.
    Returns ({fold: per_jaw}, {fold: table1-style totals})."""
    if not DETECT_WEIGHTS.exists():
        raise SystemExit(f"{DETECT_WEIGHTS} not found - run train_detect_pool.py first.")
    detect_model = YOLO(str(DETECT_WEIGHTS))
    print(f"Detect weights: {DETECT_WEIGHTS}")
    classifiers = {}
    for fold in folds:
        ckpt = MODEL_CV_DIR / f"fold{fold}" / "classify_best.pth"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} not found - fold {fold} classifier not trained yet.")
        m = build_model(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        classifiers[fold] = m
        print(f"Classify weights (fold {fold}): {ckpt}")

    per_jaw = {fold: empty_per_jaw() for fold in folds}
    totals = {fold: {"tp": 0, "fp": 0, "fn": 0, "spurious": 0} for fold in folds}
    t0 = time.time()
    for a, (jaw, image_name, rows) in enumerate(arches):
        split = rows[0]["orig_split"]
        stem = Path(image_name).stem
        gt = {fdi: box for fdi, box in load_gt_teeth(DATASET_DIR / split / "labels_json" / jaw / f"{stem}.json")}
        gt_fdi = [int(r["fdi_number"]) for r in rows]
        missing_gt = [f for f in gt_fdi if f not in gt]
        if missing_gt:
            raise SystemExit(f"{split}/{jaw}/{image_name}: CSV teeth {missing_gt} have no GT box in the label JSON")
        gt_boxes = [gt[f] for f in gt_fdi]

        image = cv2.imread(str(DATASET_DIR / split / "images" / jaw / image_name))
        if image is None:
            raise SystemExit(f"Cannot read image {split}/{jaw}/{image_name}")
        result = detect_model.predict(image, conf=CONF_THRESHOLD, verbose=False, device=str(device))[0]
        det_boxes = result.boxes.xyxy.cpu().numpy().tolist() if len(result.boxes) else []
        matched, unmatched_det, _ = match_detections_to_gt(det_boxes, gt_boxes)
        det_of_gt = {gt_i: det_i for det_i, gt_i in matched}

        for fold, model in classifiers.items():
            det_probs = crop_and_classify(image, det_boxes, model, device, eval_transform)
            det_final = resolve_duplicates_for_image(det_boxes, det_probs, jaw)
            d, tot = per_jaw[fold][jaw], totals[fold]
            for gt_i, fdi in enumerate(gt_fdi):
                d["y_true"].append(fdi % 10 - 1)
                d["y_fdi_number"].append(fdi)
                d["y_image_name"].append(image_name)
                if gt_i in det_of_gt:
                    det_i = det_of_gt[gt_i]
                    pred_class = int(det_final[det_i])
                    pred_digit = pred_class % 10 - 1
                    d["y_pred"].append(pred_digit)
                    d["y_tens_pred"].append(pred_class // 10)
                    conf_vec = [0.0] * 6
                    conf_vec[pred_digit] = float(det_probs[det_i][FDI_TO_IDX[pred_class]])
                    d["prob"].append(conf_vec)
                    tot["tp" if pred_class == fdi else "fp"] += 1
                else:
                    d["y_pred"].append(0)
                    d["y_tens_pred"].append(0)  # sentinel: never a real tens digit
                    d["prob"].append([0.0] * 6)
                    tot["fn"] += 1
            totals[fold]["spurious"] += len(unmatched_det)

        if (a + 1) % 200 == 0 or a + 1 == len(arches):
            el = time.time() - t0
            print(f"  {a + 1}/{len(arches)} arches | {el / 60:.1f} min elapsed, "
                  f"ETA {el / (a + 1) * (len(arches) - a - 1) / 60:.1f} min", flush=True)

    for fold in folds:
        for jaw in ("lower", "upper"):
            per_jaw[fold][jaw]["n_teeth"] = len(per_jaw[fold][jaw]["y_true"])
    return per_jaw, totals


def bootstrap(per_jaws, folds, complexity, summary, n_boot, seed):
    """Arch-level paired bootstrap of the fold-mean - identical procedure to
    ResNet/bootstrap_chai_groupkfold.py, pointed at this model's per_jaw dicts."""
    first = per_jaws[folds[0]]
    missing_counts = eval_metrics.build_missing_count_buckets(first)
    complexity_merged = eval_metrics.build_complexity_buckets(first, complexity, merge_classes={2, 3})
    subset_keys = {"missing": sorted(k for k, v in missing_counts.items() if v >= 1),
                   "malocclusion": sorted(k for k, v in complexity_merged.items() if v == "II+III")}
    table_subset = {"table1_missing": "missing", "table2_missing_recognition": "missing",
                    "table3_malocclusion": "malocclusion"}
    rng = np.random.default_rng(seed)
    results = {}
    for subset, keys in subset_keys.items():
        A = len(keys)
        stats = {fold: arch_stats(per_jaws[fold], keys) for fold in folds}
        weights = np.stack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(n_boot)])
        for table, sub in table_subset.items():
            if sub != subset:
                continue
            point, boot = {k: [] for k in TABLES[table]}, {k: [] for k in TABLES[table]}
            for fold in folds:
                conf, ld, td, n, recog = stats[fold]
                if table == "table2_missing_recognition":
                    p = recog_metrics_from(recog.sum(0))
                    b = recog_metrics_from(np.einsum("ba,ak->bk", weights, recog))
                else:
                    p = tooth_metrics_from(conf.sum(0), ld.sum(), td.sum(), n.sum())
                    b = tooth_metrics_from(np.einsum("ba,aij->bij", weights, conf),
                                           weights @ ld, weights @ td, weights @ n)
                for k in TABLES[table]:
                    point[k].append(float(p[k]))
                    boot[k].append(b[k])
            results[table] = {"n_arches": A}
            for k in TABLES[table]:
                mean = float(np.mean(point[k]))
                ref = summary[table][k]["mean"]
                if abs(mean - ref) > 1e-9:
                    raise SystemExit(f"Bootstrap point-estimate mismatch for {table}/{k}: {mean} vs {ref}")
                lo, hi = np.percentile(np.mean(np.stack(boot[k]), axis=0), [2.5, 97.5])
                results[table][k] = {"mean": mean, "std": summary[table][k]["std"],
                                     "ci_low": float(lo), "ci_high": float(hi)}
    return results


def print_latex(results):
    def short(x):
        return "1.00" if round(x, 3) >= 1.0 else f"{x:.3f}"[1:]
    for table, keys in TABLES.items():
        r = results[table]
        print(f"=== {table} (n_arches={r['n_arches']}) ===")
        for k in keys:
            m = r[k]
            print(f"  {k:12s} {m['mean']:.4f} +/- {m['std']:.4f}  95% CI [{m['ci_low']:.4f}, {m['ci_high']:.4f}]")
        print("  LaTeX cells: " + " & ".join(
            f"\\shortstack{{{r[k]['mean']:.4f}{{\\tiny\\,$\\pm$.{round(r[k]['std'] * 10000):04d}}}"
            f"\\\\{{\\tiny[{short(r[k]['ci_low'])},{short(r[k]['ci_high'])}]}}}}" for k in keys))
        print()


def main():
    parser = argparse.ArgumentParser(description="Ghorbani GroupKFold evaluation (Tables I-III rows).")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_arches", type=int, default=None, help="Smoke-test only: nothing is saved.")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    complexity = load_complexity_all_splits()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reuse:
        per_jaws = {}
        for fold in args.folds:
            with open(RESULTS_DIR / f"ghorbani_fold{fold}_per_jaw.pkl", "rb") as f:
                per_jaws[fold] = pickle.load(f)
        totals = None
    else:
        arches = load_test_arches()
        if args.max_arches:
            arches = arches[:args.max_arches]
        print(f"Using device: {device} | {len(arches)} test arches, {sum(len(r) for _, _, r in arches)} teeth")
        per_jaws, totals = predict_all_folds(args.folds, arches, device)
        if not args.max_arches:
            for fold in args.folds:
                with open(RESULTS_DIR / f"ghorbani_fold{fold}_per_jaw.pkl", "wb") as f:
                    pickle.dump(per_jaws[fold], f)

    per_fold = {}
    for fold in args.folds:
        per_fold[fold] = score_per_jaw(per_jaws[fold], complexity)
        print_scores(f"Ghorbani fold {fold}", per_fold[fold])
        if totals:
            t = totals[fold]
            print(f"  table1-style: TP={t['tp']} FP={t['fp']} FN={t['fn']} spurious={t['spurious']}")
    summary = aggregate(per_fold)

    if args.max_arches:
        print("\n(--max_arches smoke run: no bootstrap, nothing saved)")
        return

    if PROPOSED_TABLES.exists():
        with open(PROPOSED_TABLES, encoding="utf-8") as f:
            prop = json.load(f)["summary"]
        for table in TABLES:
            if prop[table]["n_arches"] != summary[table]["n_arches"]:
                raise SystemExit(f"{table}: n_arches {summary[table]['n_arches']} != Proposed's {prop[table]['n_arches']}")
        print("\nSubset sizes match the Proposed CV rows for every table.")

    results = bootstrap(per_jaws, args.folds, complexity, summary, args.n_boot, args.seed)
    print("\n" + "=" * 78)
    print(f"Ghorbani et al., GroupKFold test set, mean +/- std over folds {args.folds}, "
          f"arch bootstrap B={args.n_boot}")
    print("=" * 78)
    print_latex(results)

    out_path = RESULTS_DIR / "ghorbani_groupkfold_tables.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"folds": args.folds, "detector": str(DETECT_WEIGHTS), "per_fold": per_fold,
                   "summary": summary, "bootstrap": {"n_boot": args.n_boot, "seed": args.seed,
                                                     "unit": "arch", "results": results},
                   "table1_style_totals": totals}, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
