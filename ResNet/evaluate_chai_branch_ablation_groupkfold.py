"""
GroupKFold evaluation for tab:branch_ablation (the Image | Coords | Hungarian checkmark-matrix
table): scores every fold model of each row on the fixed GroupKFold held-out test set and
aggregates mean +/- std across folds, primarily on the missing-tooth subset (arches with >=1
missing tooth, same population as Table I) and additionally on the full test set.

Rows (row key -> fold models, decoding):
    image_only       ResNet/model_cv_image_only/fold{k}/best.pth   independent argmax
    meta_only        ResNet/model_cv_meta_only/fold{k}/best.pth    independent argmax
    proposed_raw     ResNet/model_cv/fold{k}/best.pth              independent argmax (before Hungarian)
    proposed         ResNet/model_cv/fold{k}/best.pth              Hungarian assignment (resolve_arch_chai)
proposed_raw and proposed share one inference pass per fold.

Metrics are Table I's (Prec/Sens/Spec/F1 macro over last digits gated by tens, LD, TD, Acc - see
evaluate_chai_groupkfold.py, whose helpers are reused here so both scripts score identically; the
"proposed" row reproduces evaluate_chai_groupkfold.py's Table I numbers exactly).

Each (model, fold)'s raw softmax probabilities on the test set are cached to
ResNet/results_cv/probs_{model}_fold{k}.npy, so --reuse re-scores without re-running inference.
A fold whose best.pth doesn't exist yet is skipped (reported), so this can be run on whichever
variants have finished. Run with the GPU free, or pass --device cpu.

Usage:
    .venv/Scripts/python.exe ResNet/evaluate_chai_branch_ablation_groupkfold.py
    .venv/Scripts/python.exe ResNet/evaluate_chai_branch_ablation_groupkfold.py --models meta_only --folds 0 1
    .venv/Scripts/python.exe ResNet/evaluate_chai_branch_ablation_groupkfold.py --reuse
    .venv/Scripts/python.exe ResNet/evaluate_chai_branch_ablation_groupkfold.py --models meta_only --folds 0 --max_arches 300 --device cpu --num_workers 0  # smoke test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
from evaluate_chai_groupkfold import (  # noqa: E402
    TestCropDataset, load_test_arches, tooth_level_with_digits, eval_metrics,
    JAW_TENS, TOOTH_METRICS, RESULTS_DIR,
)
from train_mirrored import ToothPositionClassifierNoTheta  # noqa: E402
from train_chai_branch_ablation import build_model  # noqa: E402
from postprocess import resolve_arch_chai  # noqa: E402

MODEL_DIRS = {
    "image_only": TOOTH_DIR / "model_cv_image_only",
    "meta_only": TOOTH_DIR / "model_cv_meta_only",
    "proposed": TOOTH_DIR / "model_cv",
}
# Table row -> (model whose probabilities it decodes, use Hungarian?)
ROWS = {
    "image_only": ("image_only", False),
    "meta_only": ("meta_only", False),
    "proposed_raw": ("proposed", False),
    "proposed": ("proposed", True),
}
SUBSETS = ("missing", "all")


class TestMetaOnlyDataset(TestCropDataset):
    """meta_only ignores the image - skip the crop read, keep the (img, meta) signature."""

    def __getitem__(self, idx):
        row = self.rows[idx]
        meta = torch.tensor([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])],
                            dtype=torch.float32)
        return torch.zeros(1), meta


def load_model(model_name, fold, device):
    path = MODEL_DIRS[model_name] / f"fold{fold}" / "best.pth"
    if not path.exists():
        return None, path
    if model_name == "proposed":
        model = ToothPositionClassifierNoTheta(num_classes=12, pretrained=False)
    else:
        model = build_model(model_name, num_classes=12, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model, path


def predict_probs(model, model_name, flat_rows, device, batch_size, num_workers):
    dataset = TestMetaOnlyDataset(flat_rows) if model_name == "meta_only" else TestCropDataset(flat_rows)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    out = []
    with torch.no_grad():
        for imgs, metas in loader:
            out.append(model(imgs.to(device), metas.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


def build_per_jaw(arches, probs_all, use_hungarian):
    per_jaw = {jaw: {"y_true": [], "y_pred": [], "y_tens_pred": [], "prob": [],
                     "y_fdi_number": [], "y_image_name": []} for jaw in ("lower", "upper")}
    offset = 0
    for jaw, image_name, rows in arches:
        probs = probs_all[offset:offset + len(rows)]
        offset += len(rows)
        class12_preds = resolve_arch_chai(probs) if use_hungarian else probs.argmax(axis=1)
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
    return per_jaw


def score(per_jaw):
    missing_counts = eval_metrics.build_missing_count_buckets(per_jaw)
    buckets = {
        "missing": {k: "missing" for k, v in missing_counts.items() if v >= 1},
        "all": {k: "all" for k in missing_counts},
    }
    out = {}
    for subset, arch_bucket in buckets.items():
        m = tooth_level_with_digits(per_jaw, arch_bucket, subset)
        m["n_arches"] = len(arch_bucket)
        out[subset] = m
    return out


def aggregate(scores_by_fold):
    summary = {}
    folds = sorted(scores_by_fold)
    for subset in SUBSETS:
        first = scores_by_fold[folds[0]][subset]
        s = {"n_arches": first["n_arches"], "n_teeth": first["n_teeth"], "n_folds": len(folds)}
        for k in TOOTH_METRICS:
            vals = np.array([scores_by_fold[f][subset][k] for f in folds], dtype=float)
            s[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "per_fold": vals.tolist()}
        summary[subset] = s
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate tab:branch_ablation rows under GroupKFold CV.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_DIRS), choices=list(MODEL_DIRS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--reuse", action="store_true", help="Use cached probs_*.npy where present.")
    parser.add_argument("--max_arches", type=int, default=None,
                        help="Smoke-test only: first N test arches; nothing is cached or saved.")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arches = load_test_arches()
    if args.max_arches:
        arches = arches[:args.max_arches]
    flat_rows = [row for _, _, rows in arches for row in rows]
    print(f"Using device: {device} | {len(arches)} test arches, {len(flat_rows)} teeth")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    scores = {row: {} for row in ROWS}
    for model_name in args.models:
        for fold in args.folds:
            cache = RESULTS_DIR / f"probs_{model_name}_fold{fold}.npy"
            if args.reuse and cache.exists() and not args.max_arches:
                probs = np.load(cache)
            else:
                model, path = load_model(model_name, fold, device)
                if model is None:
                    print(f"[{model_name} fold {fold}] skipped - {path} not found")
                    continue
                probs = predict_probs(model, model_name, flat_rows, device, args.batch_size, args.num_workers)
                if not args.max_arches:
                    np.save(cache, probs)
            for row, (src, use_hungarian) in ROWS.items():
                if src != model_name:
                    continue
                scores[row][fold] = score(build_per_jaw(arches, probs, use_hungarian))
                m = scores[row][fold]["missing"]
                print(f"[{row:12s} fold {fold}] missing subset: " +
                      "  ".join(f"{k}={m[k]:.4f}" for k in TOOTH_METRICS))

    summary = {row: aggregate(by_fold) for row, by_fold in scores.items() if by_fold}
    for subset in SUBSETS:
        print("\n" + "=" * 78)
        print(f"tab:branch_ablation - {subset} subset, mean +/- std over folds (GroupKFold test set)")
        print("=" * 78)
        for row, s in summary.items():
            ss = s[subset]
            print(f"{row:12s} (folds={ss['n_folds']}, n_arches={ss['n_arches']}, n_teeth={ss['n_teeth']})  " +
                  "  ".join(f"{k}={ss[k]['mean']:.4f}+/-{ss[k]['std']:.4f}" for k in TOOTH_METRICS))
            print(f"  LaTeX cells: " + " & ".join(f"{ss[k]['mean']:.4f}{{\\tiny\\,$\\pm$.{round(ss[k]['std'] * 10000):04d}}}"
                                                  for k in TOOTH_METRICS))

    if args.max_arches:
        print("\n(--max_arches smoke run: nothing saved)")
        return
    out_path = RESULTS_DIR / "chai_branch_ablation_groupkfold.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"per_fold": {r: {str(k): v for k, v in d.items()} for r, d in scores.items()},
                   "summary": summary}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
