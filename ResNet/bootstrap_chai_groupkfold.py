"""
Arch-level bootstrap 95% CIs for the Proposed row of Tables I-III under GroupKFold CV, built from
the per-fold per_jaw pickles evaluate_chai_groupkfold.py saved (ResNet/results_cv/
chai_fold{k}_per_jaw.pkl) - no inference, CPU only.

What the CI describes: the uncertainty of the reported 10-fold MEAN due to test-set sampling.
Each of B resamples draws the subset's test ARCHES with replacement (teeth within an arch are
correlated, so the arch is the resampling unit), applies the SAME draw to all 10 fold models,
computes each fold's metric on it, and averages across folds; the CI is the 2.5/97.5 percentile of
those B fold-means. The fold-to-fold std (training variability) stays as reported by
evaluate_chai_groupkfold.py - the two answer different questions.

For speed every metric is computed from per-arch sufficient statistics (a 6x7 true-digit x
gated-prediction confusion matrix plus last/tens-digit hit counts per arch for Tables I/III;
tp/fp/fn/tn position counts per arch for Table II), so a resample is just a weighted sum over
arches. The point estimates are checked against chai_groupkfold_tables.json before bootstrapping.

Usage:
    .venv/Scripts/python.exe ResNet/bootstrap_chai_groupkfold.py [--n_boot 2000] [--seed 0]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
from evaluate_chai_groupkfold import (  # noqa: E402
    eval_metrics, load_complexity_all_splits, JAW_TENS, TOOTH_METRICS, RECOG_METRICS, RESULTS_DIR,
)

WRONG_QUADRANT = eval_metrics.WRONG_QUADRANT  # gated-prediction sentinel (column 6)
TABLES = {"table1_missing": TOOTH_METRICS, "table2_missing_recognition": RECOG_METRICS,
          "table3_malocclusion": TOOTH_METRICS}


def arch_stats(per_jaw, arch_keys):
    """Per-arch sufficient statistics, rows aligned with arch_keys:
    conf (A,6,7) true digit x gated pred, ld/td/n (A,) hit counts, recog (A,4) tp/fp/fn/tn."""
    index = {k: i for i, k in enumerate(arch_keys)}
    A = len(arch_keys)
    conf = np.zeros((A, 6, 7))
    ld, td, n = np.zeros(A), np.zeros(A), np.zeros(A)
    true_sets = [set() for _ in range(A)]
    pred_sets = [set() for _ in range(A)]
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        gated = eval_metrics.gate_by_tens(d["y_pred"], d["y_tens_pred"], d["y_fdi_number"])
        for t, p, g, tp, fdi, name in zip(d["y_true"], d["y_pred"], gated, d["y_tens_pred"],
                                          d["y_fdi_number"], d["y_image_name"]):
            i = index.get((jaw, name))
            if i is None:
                continue
            conf[i, t, g] += 1
            ld[i] += p == t
            td[i] += tp == fdi // 10
            n[i] += 1
            true_sets[i].add(fdi)
            pred_sets[i].add(tp * 10 + p + 1)
    recog = np.zeros((A, 4))
    for i, (jaw, _) in enumerate(arch_keys):
        for tens in JAW_TENS[jaw]:
            for digit in range(1, 7):
                pos = tens * 10 + digit
                gt_m, pr_m = pos not in true_sets[i], pos not in pred_sets[i]
                recog[i] += [gt_m and pr_m, (not gt_m) and pr_m, gt_m and not pr_m, (not gt_m) and not pr_m]
    return conf, ld, td, n, recog


def tooth_metrics_from(conf, ld, td, n):
    """conf (..., 6, 7) -> dict of arrays (...), matching compute_tooth_level_metrics_by_bucket
    (macro over 6 last-digit labels, zero_division=0) plus LD/TD."""
    tp = np.diagonal(conf[..., :, :6], axis1=-2, axis2=-1)          # (..., 6)
    pred_c = conf[..., :, :6].sum(axis=-2)                          # predicted as c
    true_c = conf.sum(axis=-1)                                      # support of c
    total = conf.sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        prec_c = np.where(pred_c > 0, tp / pred_c, 0.0)
        rec_c = np.where(true_c > 0, tp / true_c, 0.0)
        f1_c = np.where(prec_c + rec_c > 0, 2 * prec_c * rec_c / (prec_c + rec_c), 0.0)
        fp_c = pred_c - tp
        tn_c = total[..., None] - true_c - fp_c
        spec_c = np.where(tn_c + fp_c > 0, tn_c / (tn_c + fp_c), np.nan)
    return {
        "precision": prec_c.mean(-1), "recall": rec_c.mean(-1), "specificity": np.nanmean(spec_c, -1),
        "f1": f1_c.mean(-1), "last_digit": ld / n, "tens_digit": td / n, "accuracy": tp.sum(-1) / total,
    }


def recog_metrics_from(r):
    tp, fp, fn, tn = r[..., 0], r[..., 1], r[..., 2], r[..., 3]
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return {"precision": prec, "recall": rec, "specificity": tn / (tn + fp),
            "f1": 2 * prec * rec / (prec + rec), "accuracy": (tp + tn) / (tp + fp + fn + tn)}


def main():
    parser = argparse.ArgumentParser(description="Arch-level bootstrap CIs for the CV Proposed row of Tables I-III.")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(RESULTS_DIR / "chai_groupkfold_tables.json", encoding="utf-8") as f:
        reference = json.load(f)
    complexity = load_complexity_all_splits()

    per_jaws = {}
    for fold in args.folds:
        with open(RESULTS_DIR / f"chai_fold{fold}_per_jaw.pkl", "rb") as f:
            per_jaws[fold] = pickle.load(f)

    first = per_jaws[args.folds[0]]
    missing_counts = eval_metrics.build_missing_count_buckets(first)
    complexity_merged = eval_metrics.build_complexity_buckets(first, complexity, merge_classes={2, 3})
    subset_keys = {
        "missing": sorted(k for k, v in missing_counts.items() if v >= 1),
        "malocclusion": sorted(k for k, v in complexity_merged.items() if v == "II+III"),
    }
    table_subset = {"table1_missing": "missing", "table2_missing_recognition": "missing",
                    "table3_malocclusion": "malocclusion"}

    rng = np.random.default_rng(args.seed)
    results = {}
    for subset, keys in subset_keys.items():
        A = len(keys)
        stats = {fold: arch_stats(per_jaws[fold], keys) for fold in args.folds}
        # Resample weights: how many times each arch is drawn, shared by every fold (paired).
        weights = np.stack([np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(args.n_boot)])  # (B, A)

        for table, sub in table_subset.items():
            if sub != subset:
                continue
            point, boot = {k: [] for k in TABLES[table]}, {k: [] for k in TABLES[table]}
            for fold in args.folds:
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
                ref = reference["summary"][table][k]["mean"]
                if abs(mean - ref) > 1e-9:
                    raise SystemExit(f"Point-estimate mismatch for {table}/{k}: {mean} vs reference {ref}")
                fold_means = np.mean(np.stack(boot[k]), axis=0)  # (B,)
                lo, hi = np.percentile(fold_means, [2.5, 97.5])
                results[table][k] = {"mean": mean, "std": reference["summary"][table][k]["std"],
                                     "ci_low": float(lo), "ci_high": float(hi)}

    print(f"Point estimates match chai_groupkfold_tables.json for every metric (folds {args.folds}).")
    print(f"Arch-level bootstrap, B={args.n_boot}, seed={args.seed}, same draw across folds.\n")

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

    out_path = RESULTS_DIR / "chai_groupkfold_bootstrap.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"n_boot": args.n_boot, "seed": args.seed, "folds": args.folds,
                   "unit": "arch", "results": results}, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
