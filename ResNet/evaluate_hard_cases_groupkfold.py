"""
Hard-case evaluation (advisor feedback 2026-11-25, todo 11-b): the Table I missing-tooth subset
(>=1 missing tooth) shows only a small Ghorbani-vs-Proposed gap, so score harder subsets of the same
GroupKFold held-out test set with the same metric code as Table I:
  - arches with exactly 1, >=2, >=3 missing teeth
  - missing-tooth arches that are also Class II+III / Class III malocclusion

Methods (all 10 GroupKFold fold models, mean +/- std over folds, conditional on GT teeth and jaw):
  - proposed      : ResNet/results_cv/chai_fold{k}_per_jaw.pkl (image + coords + Hungarian)
  - image_only_h  : ResNet/results_cv/probs_image_only_fold{k}.npy + Hungarian (built here)
  - ghorbani      : comparison/ghorbani/results_cv/ghorbani_fold{k}_per_jaw.pkl

Also reports arch-level Exact-Match (every tooth of the arch gets the right FDI number) and paired
fold-wise differences proposed - ghorbani / proposed - image_only_h.

Usage:
    .venv/Scripts/python.exe ResNet/evaluate_hard_cases_groupkfold.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
import evaluate_chai_groupkfold as E  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
GHORBANI = TOOTH_DIR.parent / "comparison" / "ghorbani" / "results_cv"
OUT = RESULTS / "hard_cases_groupkfold.json"
N_FOLDS = 10
METRICS = ("precision", "recall", "specificity", "f1", "last_digit", "tens_digit", "accuracy", "exact_match")


def per_jaw_from_probs(probs_all, arches):
    """Same construction as evaluate_chai_groupkfold.predict_fold, from saved probabilities."""
    per_jaw = {jaw: {"y_true": [], "y_pred": [], "y_tens_pred": [], "prob": [],
                     "y_fdi_number": [], "y_image_name": []} for jaw in ("lower", "upper")}
    offset = 0
    for jaw, image_name, rows in arches:
        probs = probs_all[offset:offset + len(rows)]
        offset += len(rows)
        preds = E.resolve_arch_chai(probs)
        d = per_jaw[jaw]
        for i, row in enumerate(rows):
            c = int(preds[i])
            lq, digit0 = c // 6, c % 6
            conf = [0.0] * 6
            conf[digit0] = float(probs[i, c])
            d["y_true"].append(int(row["fdi_last_digit"]) - 1)
            d["y_pred"].append(digit0)
            d["y_tens_pred"].append(E.JAW_TENS[jaw][lq])
            d["prob"].append(conf)
            d["y_fdi_number"].append(int(row["fdi_number"]))
            d["y_image_name"].append(image_name)
    assert offset == len(probs_all)
    for jaw in per_jaw:
        per_jaw[jaw]["n_teeth"] = len(per_jaw[jaw]["y_true"])
    return per_jaw


def exact_match(per_jaw, bucket, key):
    ok = {}
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        for t, p, tp, n, name in zip(d["y_true"], d["y_pred"], d["y_tens_pred"], d["y_fdi_number"], d["y_image_name"]):
            k = (jaw, name)
            if bucket.get(k) != key:
                continue
            ok[k] = ok.get(k, True) and (p == t) and (tp == n // 10)
    return float(np.mean(list(ok.values()))), len(ok)


def build_subsets(ref_per_jaw, complexity_by_image):
    miss = E.eval_metrics.build_missing_count_buckets(ref_per_jaw)
    cx = E.eval_metrics.build_complexity_buckets(ref_per_jaw, complexity_by_image)
    subsets = {
        "missing_ge1": {k for k, v in miss.items() if v >= 1},
        "missing_eq1": {k for k, v in miss.items() if v == 1},
        "missing_ge2": {k for k, v in miss.items() if v >= 2},
        "missing_ge3": {k for k, v in miss.items() if v >= 3},
        "missing_ge1_classII_III": {k for k, v in miss.items() if v >= 1 and cx.get(k) in (2, 3)},
        "missing_ge1_classIII": {k for k, v in miss.items() if v >= 1 and cx.get(k) == 3},
        "missing_ge2_classII_III": {k for k, v in miss.items() if v >= 2 and cx.get(k) in (2, 3)},
    }
    return subsets, miss, cx


def score(per_jaw, subset):
    bucket = {k: "in" for k in subset}
    m = E.tooth_level_with_digits(per_jaw, bucket, "in")
    m["exact_match"], m["n_arches"] = exact_match(per_jaw, bucket, "in")
    return m


def main():
    arches = E.load_test_arches()
    complexity_by_image = E.load_complexity_all_splits()
    with open(RESULTS / "chai_fold0_per_jaw.pkl", "rb") as f:
        ref = pickle.load(f)
    subsets, miss, cx = build_subsets(ref, complexity_by_image)
    print("complexity label values seen:", sorted({v for v in cx.values()}, key=str))
    for s, ks in subsets.items():
        print(f"{s:26s} n_arches={len(ks)}")

    per_fold = {m: {s: [] for s in subsets} for m in ("proposed", "image_only_h", "ghorbani")}
    for k in range(N_FOLDS):
        pj = {}
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            pj["proposed"] = pickle.load(f)
        with open(GHORBANI / f"ghorbani_fold{k}_per_jaw.pkl", "rb") as f:
            pj["ghorbani"] = pickle.load(f)
        pj["image_only_h"] = per_jaw_from_probs(np.load(RESULTS / f"probs_image_only_fold{k}.npy"), arches)
        for m in per_fold:
            for s, ks in subsets.items():
                per_fold[m][s].append(score(pj[m], ks))
        print(f"fold {k} done")

    summary = {}
    for m in per_fold:
        summary[m] = {}
        for s in subsets:
            rows = per_fold[m][s]
            summary[m][s] = {"n_arches": rows[0]["n_arches"], "n_teeth": rows[0]["n_teeth"]}
            for met in METRICS:
                v = np.array([r[met] for r in rows], float)
                summary[m][s][met] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "per_fold": v.tolist()}
    paired = {}
    for other in ("ghorbani", "image_only_h"):
        paired[f"proposed_minus_{other}"] = {}
        for s in subsets:
            paired[f"proposed_minus_{other}"][s] = {}
            for met in ("accuracy", "exact_match", "tens_digit", "last_digit"):
                d = np.array(summary["proposed"][s][met]["per_fold"]) - np.array(summary[other][s][met]["per_fold"])
                paired[f"proposed_minus_{other}"][s][met] = {
                    "mean": float(d.mean()), "std": float(d.std(ddof=1)), "proposed_better": int((d > 0).sum())}

    OUT.write_text(json.dumps({"subsets": {s: len(v) for s, v in subsets.items()}, "summary": summary,
                               "paired": paired}, indent=2), encoding="utf-8")

    for s in subsets:
        print(f"\n=== {s} (n_arches={summary['proposed'][s]['n_arches']}, n_teeth={summary['proposed'][s]['n_teeth']}) ===")
        for m in per_fold:
            r = summary[m][s]
            print(f"  {m:13s} " + "  ".join(f"{met[:5]} {r[met]['mean']*100:6.2f}±{r[met]['std']*100:4.2f}" for met in METRICS))
        for other in ("ghorbani", "image_only_h"):
            p = paired[f"proposed_minus_{other}"][s]
            print(f"  proposed-{other:12s} acc {p['accuracy']['mean']*100:+.2f}pp ({p['accuracy']['proposed_better']}/10)  "
                  f"EM {p['exact_match']['mean']*100:+.2f}pp ({p['exact_match']['proposed_better']}/10)")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
