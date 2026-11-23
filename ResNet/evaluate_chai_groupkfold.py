"""
GroupKFold counterpart of evaluate_chai.py: scores each fold's trained model
(ResNet/model_cv/fold{k}/best.pth, from train_chai_groupkfold.py) on the fixed GroupKFold held-out
test set (cv_role=="test" rows of ResNet/csv/features_groupkfold.csv), then aggregates the
Proposed row of access.tex's Tables I-III as mean +/- std across the folds:
  - Table I   (tab:missing):               per-tooth Prec/Sens/Spec/F1/LD/TD/Acc, arches with >=1 missing tooth
  - Table II  (tab:missing_recognition):   per-position missing-tooth recognition, same missing-tooth arches
  - Table III (tab:arch_level_by_complexity): per-tooth Prec/Sens/Spec/F1/LD/TD/Acc, Class II+III arches

Metric conventions match the published tables (verify with --score_pkl on the old single-split
ResNet/results/chai_per_jaw.pkl, which should reproduce the current Proposed rows exactly):
  - Prec/Sens/Spec/F1: macro over the 6 last-digit classes, gated by tens (functions/eval_metrics.py)
  - LD: last digit correct (ignoring tens); TD: tens digit correct; Acc: full FDI number correct
  - Table II: each of the 12 FDI positions of an arch is a binary label, positive = missing; a
    position is predicted missing when no tooth's final (post-Hungarian) FDI number claims it

Crops are read from the same precrop cache (ResNet/cropped_tooth/{orig_split}/{jaw}/{stem}_{fdi}.jpg)
the fold models were trained on (see train_chai_groupkfold.py's ToothDatasetChaiCV), not re-derived
from the full arch photo like evaluate_chai.py does - every number here is new anyway, so train/eval
crop consistency matters more than bit-matching the old single-split figures.

Each fold's per_jaw is pickled to ResNet/results_cv/chai_fold{k}_per_jaw.pkl, so --reuse can
re-aggregate without re-running inference. Run only when no training is using the GPU/RAM.

Usage:
    .venv/Scripts/python.exe ResNet/evaluate_chai_groupkfold.py                 # all 10 folds
    .venv/Scripts/python.exe ResNet/evaluate_chai_groupkfold.py --folds 0 1 2   # subset
    .venv/Scripts/python.exe ResNet/evaluate_chai_groupkfold.py --reuse         # re-aggregate saved pickles
    .venv/Scripts/python.exe ResNet/evaluate_chai_groupkfold.py --score_pkl ResNet/results/chai_per_jaw.pkl
    .venv/Scripts/python.exe ResNet/evaluate_chai_groupkfold.py --folds 0 1 --max_arches 300 --num_workers 0 --device cpu  # smoke test
"""
import argparse
import csv
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

TOOTH_DIR = Path(__file__).resolve().parent
_bootstrap_root = TOOTH_DIR.parent
if str(_bootstrap_root) not in sys.path:
    sys.path.append(str(_bootstrap_root))
from config import PathConfig
PROJECT_ROOT = PathConfig.ROOT
DATASET_DIR = PROJECT_ROOT.parent / "dataset"
CSV_PATH = TOOTH_DIR / "csv" / "features_groupkfold.csv"
CROP_CACHE_DIR = TOOTH_DIR / "cropped_tooth"
MODEL_CV_DIR = TOOTH_DIR / "model_cv"
RESULTS_DIR = TOOTH_DIR / "results_cv"

if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
from train_mirrored import ToothPositionClassifierNoTheta  # noqa: E402
from postprocess import resolve_arch_chai  # noqa: E402

# This jaw's two tens values, in local-index order (0, 1) - matches functions/features/main_chai.py.
JAW_TENS = {"upper": (1, 2), "lower": (3, 4)}
TOOTH_METRICS = ("precision", "recall", "specificity", "f1", "last_digit", "tens_digit", "accuracy")
RECOG_METRICS = ("precision", "recall", "specificity", "f1", "accuracy")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_metrics = load_module("chai_eval_metrics_cv", PROJECT_ROOT / "functions" / "eval_metrics.py")
complexity_build = load_module("chai_complexity_labels_cv", PROJECT_ROOT / "functions" / "features" / "complexity_labels.py")

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class TestCropDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        stem = Path(row["image_name"]).stem
        crop_path = CROP_CACHE_DIR / row["orig_split"] / row["jaw"] / f"{stem}_{row['fdi_number']}.jpg"
        image = Image.open(crop_path).convert("RGB")
        meta = torch.tensor([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])],
                            dtype=torch.float32)
        return val_transform(image), meta


def load_test_arches():
    """[(jaw, image_name, [rows...]), ...] for every cv_role=="test" arch, in CSV order."""
    arches = {}
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cv_role"] != "test":
                continue
            arches.setdefault((row["jaw"], row["image_name"]), []).append(row)
    return [(jaw, name, rows) for (jaw, name), rows in arches.items()]


def load_complexity_all_splits():
    """image_name -> complexity class, merged over train/val/test metadata, since the GroupKFold
    test set draws arches from all three original split directories."""
    merged = {}
    for split in ("train", "val", "test"):
        merged.update(complexity_build.load_complexity_labels(DATASET_DIR, split))
    return merged


def predict_fold(fold, arches, device, batch_size, num_workers):
    model_path = MODEL_CV_DIR / f"fold{fold}" / "best.pth"
    model = ToothPositionClassifierNoTheta(num_classes=12, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"[fold {fold}] Loaded {model_path}")

    flat_rows = [row for _, _, rows in arches for row in rows]
    loader = DataLoader(TestCropDataset(flat_rows), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    probs_all = []
    with torch.no_grad():
        for i, (imgs, metas) in enumerate(loader):
            probs_all.append(model(imgs.to(device), metas.to(device)).cpu().numpy())
            if (i + 1) % 50 == 0:
                print(f"  [fold {fold}] {min((i + 1) * batch_size, len(flat_rows))}/{len(flat_rows)} teeth")
    probs_all = np.concatenate(probs_all, axis=0)

    per_jaw = {jaw: {"y_true": [], "y_pred": [], "y_tens_pred": [], "prob": [],
                     "y_fdi_number": [], "y_image_name": []} for jaw in ("lower", "upper")}
    offset = 0
    for jaw, image_name, rows in arches:
        probs = probs_all[offset:offset + len(rows)]
        offset += len(rows)
        class12_preds = resolve_arch_chai(probs)
        d = per_jaw[jaw]
        for i, row in enumerate(rows):
            class12 = int(class12_preds[i])
            local_quadrant, digit0 = class12 // 6, class12 % 6
            conf_vec = [0.0] * 6
            conf_vec[digit0] = float(probs[i, class12])
            d["y_true"].append(int(row["fdi_last_digit"]) - 1)
            d["y_pred"].append(digit0)
            d["y_tens_pred"].append(JAW_TENS[jaw][local_quadrant])
            d["prob"].append(conf_vec)
            d["y_fdi_number"].append(int(row["fdi_number"]))
            d["y_image_name"].append(image_name)
    for jaw in ("lower", "upper"):
        per_jaw[jaw]["n_teeth"] = len(per_jaw[jaw]["y_true"])
    return per_jaw


def tooth_level_with_digits(per_jaw, arch_bucket, bucket_key):
    """Table I/III row: eval_metrics' gated macro Prec/Sens/Spec/F1/Acc, plus LD/TD accuracy over
    the same teeth."""
    m = dict(eval_metrics.compute_tooth_level_metrics_by_bucket(
        per_jaw, arch_bucket, pred_key="y_pred", tens_pred_key="y_tens_pred")[bucket_key])
    ld_hits, td_hits = [], []
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        for t, p, tp, n, name in zip(d["y_true"], d["y_pred"], d["y_tens_pred"],
                                     d["y_fdi_number"], d["y_image_name"]):
            if arch_bucket.get((jaw, name)) != bucket_key:
                continue
            ld_hits.append(p == t)
            td_hits.append(tp == n // 10)
    m["last_digit"] = float(np.mean(ld_hits))
    m["tens_digit"] = float(np.mean(td_hits))
    return m


def missing_recognition(per_jaw, missing_arches):
    """Table II: per-position presence/absence over the 12 FDI positions of each missing-tooth arch,
    positive class = missing."""
    true_sets, pred_sets = {}, {}
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        for p, tp, n, name in zip(d["y_pred"], d["y_tens_pred"], d["y_fdi_number"], d["y_image_name"]):
            key = (jaw, name)
            if key not in missing_arches:
                continue
            true_sets.setdefault(key, set()).add(n)
            pred_sets.setdefault(key, set()).add(tp * 10 + p + 1)

    tp_ = fp = fn = tn = 0
    for (jaw, name), true_set in true_sets.items():
        pred_set = pred_sets[(jaw, name)]
        for tens in JAW_TENS[jaw]:
            for digit in range(1, 7):
                pos = tens * 10 + digit
                gt_missing, pred_missing = pos not in true_set, pos not in pred_set
                tp_ += gt_missing and pred_missing
                fp += (not gt_missing) and pred_missing
                fn += gt_missing and not pred_missing
                tn += (not gt_missing) and not pred_missing
    precision = tp_ / (tp_ + fp) if (tp_ + fp) else float("nan")
    recall = tp_ / (tp_ + fn) if (tp_ + fn) else float("nan")
    return {
        "n_arches": len(true_sets),
        "n_positions": tp_ + fp + fn + tn,
        "precision": precision,
        "recall": recall,
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": 2 * precision * recall / (precision + recall) if (precision + recall) else float("nan"),
        "accuracy": (tp_ + tn) / (tp_ + fp + fn + tn),
    }


def score_per_jaw(per_jaw, complexity_by_image):
    missing_buckets = eval_metrics.build_missing_count_buckets(per_jaw)
    missing_2way = {k: ("missing" if v >= 1 else "complete") for k, v in missing_buckets.items()}
    missing_arches = {k for k, v in missing_2way.items() if v == "missing"}
    complexity_merged = eval_metrics.build_complexity_buckets(per_jaw, complexity_by_image, merge_classes={2, 3})

    table1 = tooth_level_with_digits(per_jaw, missing_2way, "missing")
    table1["n_arches"] = len(missing_arches)
    table3 = tooth_level_with_digits(per_jaw, complexity_merged, "II+III")
    table3["n_arches"] = sum(1 for v in complexity_merged.values() if v == "II+III")
    table2 = missing_recognition(per_jaw, missing_arches)
    return {"table1_missing": table1, "table2_missing_recognition": table2, "table3_malocclusion": table3}


def print_scores(title, scores):
    print(f"\n=== {title} ===")
    for table, keys in (("table1_missing", TOOTH_METRICS), ("table2_missing_recognition", RECOG_METRICS),
                        ("table3_malocclusion", TOOTH_METRICS)):
        s = scores[table]
        n = f"n_teeth={s['n_teeth']}" if "n_teeth" in s else f"n_positions={s['n_positions']}"
        print(f"{table:28s} n_arches={s['n_arches']} {n}  " + "  ".join(f"{k}={s[k]:.4f}" for k in keys))


def aggregate(per_fold):
    """mean / std (ddof=1, across folds) for every metric of every table."""
    summary = {}
    first = next(iter(per_fold.values()))
    for table, keys in (("table1_missing", TOOTH_METRICS), ("table2_missing_recognition", RECOG_METRICS),
                        ("table3_malocclusion", TOOTH_METRICS)):
        summary[table] = {"n_arches": first[table]["n_arches"]}
        if "n_teeth" in first[table]:
            summary[table]["n_teeth"] = first[table]["n_teeth"]
        else:
            summary[table]["n_positions"] = first[table]["n_positions"]
        for k in keys:
            vals = np.array([per_fold[f][table][k] for f in sorted(per_fold)], dtype=float)
            summary[table][k] = {"mean": float(vals.mean()),
                                 "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                 "per_fold": vals.tolist()}
    return summary


def print_summary(summary, folds):
    print("\n" + "=" * 78)
    print(f"Proposed (Ours), GroupKFold test set, mean +/- std over folds {folds}")
    print("=" * 78)
    for table, keys in (("table1_missing", TOOTH_METRICS), ("table2_missing_recognition", RECOG_METRICS),
                        ("table3_malocclusion", TOOTH_METRICS)):
        s = summary[table]
        n = f"n_teeth={s['n_teeth']}" if "n_teeth" in s else f"n_positions={s['n_positions']}"
        print(f"\n{table}  (n_arches={s['n_arches']}, {n})")
        for k in keys:
            print(f"  {k:12s} {s[k]['mean']:.4f} +/- {s[k]['std']:.4f}")
        print("  LaTeX cells: " + " & ".join(f"{s[k]['mean']:.4f}$\\pm${s[k]['std']:.4f}" for k in keys))


def main():
    parser = argparse.ArgumentParser(description="Evaluate GroupKFold fold models on the held-out test set (Tables I-III).")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--reuse", action="store_true",
                        help="Load each fold's saved per_jaw pickle instead of re-running inference.")
    parser.add_argument("--score_pkl", type=str, default=None,
                        help="Just score one existing per_jaw pickle (e.g. the old single-split "
                             "ResNet/results/chai_per_jaw.pkl, with old test-split complexity labels) "
                             "to check the metric definitions against the published tables, then exit.")
    parser.add_argument("--device", type=str, default=None,
                        help="Force a device (e.g. cpu, for a smoke test while training holds the GPU); default: cuda if available.")
    parser.add_argument("--max_arches", type=int, default=None,
                        help="Smoke-test only: score just the first N test arches (results are NOT "
                             "saved, so a smoke run never overwrites real per-fold pickles).")
    args = parser.parse_args()

    if args.score_pkl:
        with open(args.score_pkl, "rb") as f:
            per_jaw = pickle.load(f)
        print_scores(f"{args.score_pkl} (old test split)",
                     score_per_jaw(per_jaw, complexity_build.load_complexity_labels(DATASET_DIR, "test")))
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    complexity_by_image = load_complexity_all_splits()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arches = None if args.reuse else load_test_arches()
    if arches is not None and args.max_arches:
        arches = arches[:args.max_arches]
    if arches is not None:
        print(f"Using device: {device} | {len(arches)} test arches, {sum(len(r) for _, _, r in arches)} teeth")

    per_fold = {}
    for fold in args.folds:
        pkl_path = RESULTS_DIR / f"chai_fold{fold}_per_jaw.pkl"
        if args.reuse:
            with open(pkl_path, "rb") as f:
                per_jaw = pickle.load(f)
        else:
            per_jaw = predict_fold(fold, arches, device, args.batch_size, args.num_workers)
            if not args.max_arches:
                with open(pkl_path, "wb") as f:
                    pickle.dump(per_jaw, f)
        per_fold[fold] = score_per_jaw(per_jaw, complexity_by_image)
        print_scores(f"fold {fold}", per_fold[fold])

    summary = aggregate(per_fold)
    print_summary(summary, args.folds)
    if args.max_arches:
        print("\n(--max_arches smoke run: nothing saved)")
        return
    out_path = RESULTS_DIR / "chai_groupkfold_tables.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"folds": args.folds, "per_fold": per_fold, "summary": summary}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
