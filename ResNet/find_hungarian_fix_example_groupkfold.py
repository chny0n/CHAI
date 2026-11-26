"""
Find candidate examples for Figure 3 (Hungarian assignment resolving a capacity-1 violation) on the
GroupKFold held-out TEST set, using the 10 fold models' saved raw softmax outputs
(results_cv/probs_proposed_fold{k}.npy, rows in evaluate_chai_groupkfold.load_test_arches order).

A candidate arch: under a fold model's raw argmax, two (or more) teeth claim the same class12 and the
arch is wrong; after Hungarian assignment (postprocess.resolve_arch_chai) every tooth is correct.
Candidates are ranked by how many of the 10 fold models show this same fix, preferring a single
colliding pair. Torch-free (numpy/scipy only).

Usage:
    .venv/Scripts/python.exe ResNet/find_hungarian_fix_example_groupkfold.py
"""
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOOTH_DIR = Path(__file__).resolve().parent
sys.path.append(str(TOOTH_DIR))
from postprocess import resolve_arch_chai  # noqa: E402

CSV_PATH = TOOTH_DIR / "csv" / "features_groupkfold.csv"
RESULTS = TOOTH_DIR / "results_cv"
OUT = RESULTS / "hungarian_fix_candidates_groupkfold.json"
JAW_TENS = {"lower": (3, 4), "upper": (1, 2)}


def load_test_arches():
    arches = {}
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cv_role"] == "test":
                arches.setdefault((row["jaw"], row["image_name"]), []).append(row)
    return [(jaw, name, rows) for (jaw, name), rows in arches.items()]


def decode(jaw, c):
    return int(JAW_TENS[jaw][int(c) // 6] * 10 + int(c) % 6 + 1)


def main():
    arches = load_test_arches()
    hits = defaultdict(dict)  # (jaw, name) -> fold -> info
    for k in range(10):
        probs_all = np.load(RESULTS / f"probs_proposed_fold{k}.npy")
        # sanity: Hungarian on these probs must reproduce the saved fold-k Table I predictions
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            pj = pickle.load(f)
        saved = {jaw: list(zip(pj[jaw]["y_tens_pred"], pj[jaw]["y_pred"])) for jaw in pj}
        pos = {"lower": 0, "upper": 0}
        off = 0
        for jaw, name, rows in arches:
            pr = probs_all[off:off + len(rows)]
            off += len(rows)
            hung = resolve_arch_chai(pr)
            for c in hung:
                assert saved[jaw][pos[jaw]] == (JAW_TENS[jaw][c // 6], c % 6), (k, jaw, name)
                pos[jaw] += 1
            raw = pr.argmax(1)
            truth = [int(r["fdi_number"]) for r in rows]
            cnt = Counter(raw.tolist())
            dup = {c for c, n in cnt.items() if n > 1}
            raw_ok = all(decode(jaw, c) == t for c, t in zip(raw, truth))
            hung_ok = all(decode(jaw, c) == t for c, t in zip(hung, truth))
            if dup and not raw_ok and hung_ok:
                info = {"dup_classes": sorted(dup), "n_changed": int((raw != hung).sum()), "teeth": []}
                for i, (c_raw, c_h, t) in enumerate(zip(raw, hung, truth)):
                    if c_raw in dup or c_raw != c_h:
                        info["teeth"].append({"fdi_true": int(t), "raw_class": int(c_raw), "raw_fdi": decode(jaw, c_raw),
                                              "raw_prob": round(float(pr[i, c_raw]) * 100, 1),
                                              "hung_class": int(c_h), "hung_fdi": decode(jaw, c_h),
                                              "hung_prob": round(float(pr[i, c_h]) * 100, 1)})
                hits[(jaw, name)][k] = info
        assert off == len(probs_all)
    print("sanity check passed: Hungarian on saved probs reproduces Table I predictions for all 10 folds")

    ranked = sorted(hits.items(), key=lambda kv: (-len(kv[1]),
                                                  np.mean([v["n_changed"] for v in kv[1].values()])))
    out = []
    for (jaw, name), folds in ranked[:15]:
        simple = [k for k, v in folds.items() if len(v["dup_classes"]) == 1 and v["n_changed"] == 1]
        out.append({"jaw": jaw, "image_name": name, "n_folds": len(folds), "simple_folds": simple,
                    "per_fold": {str(k): v for k, v in folds.items()}})
        print(f"\n{jaw}/{name}: fixed in {len(folds)}/10 folds; single-pair/one-change folds {simple}")
        for k, v in list(folds.items())[:3]:
            print(f"  fold {k}: " + "; ".join(
                f"FDI{t['fdi_true']} raw->{t['raw_fdi']}({t['raw_prob']}%) hung->{t['hung_fdi']}({t['hung_prob']}%)"
                for t in v["teeth"]))
    print(f"\narches with a Hungarian fix in >=1 fold: {len(hits)}")

    # Figure-friendly cases: one colliding pair, one tooth moved, and the moved tooth's Hungarian class
    # still carries a visible share of probability (>= 20%), so the reassignment reads naturally.
    moderate = []
    for (jaw, name), folds in hits.items():
        for k, v in folds.items():
            if len(v["dup_classes"]) != 1 or v["n_changed"] != 1:
                continue
            moved = [t for t in v["teeth"] if t["raw_class"] != t["hung_class"]][0]
            if moved["hung_prob"] >= 20:
                moderate.append({"jaw": jaw, "image_name": name, "fold": k, "n_folds_fixed": len(folds),
                                 "teeth": v["teeth"]})
    moderate.sort(key=lambda m: (-m["n_folds_fixed"], -[t for t in m["teeth"] if t["raw_class"] != t["hung_class"]][0]["hung_prob"]))
    print(f"\nfigure-friendly single-pair cases (moved tooth keeps >=20%): {len(moderate)}")
    for m in moderate[:12]:
        print(f"  {m['jaw']}/{m['image_name']} fold {m['fold']} (fixed in {m['n_folds_fixed']}/10): " + "; ".join(
            f"FDI{t['fdi_true']} raw {t['raw_fdi']}({t['raw_prob']}%) -> {t['hung_fdi']}({t['hung_prob']}%)" for t in m["teeth"]))
    OUT.write_text(json.dumps({"top_by_fold_count": out, "figure_friendly": moderate[:50]}, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
