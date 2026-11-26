"""
Arch-level bootstrap 95% CIs (same procedure as bootstrap_chai_groupkfold.py) for the Table I
missing-pattern blocks and the Exact-Match column: Proposed and Ghorbani, subsets
all_missing / symmetric / asymmetric / unilateral / incisor.

Each resample draws the subset's arches with replacement, applies the same draw to all 10 fold
models, averages the metric over folds; CI = 2.5/97.5 percentiles of those fold means.
Point estimates are checked against hard_cases_asym_groupkfold.json.

Usage:
    .venv/Scripts/python.exe ResNet/bootstrap_hard_cases_groupkfold.py [--n_boot 2000] [--seed 0]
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
from bootstrap_chai_groupkfold import arch_stats, tooth_metrics_from  # noqa: E402
import evaluate_hard_cases_asym_groupkfold as A  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
GHORBANI = TOOTH_DIR.parent / "comparison" / "ghorbani" / "results_cv"
OUT = RESULTS / "hard_cases_bootstrap_groupkfold.json"
METRICS = ("precision", "recall", "specificity", "f1", "last_digit", "tens_digit", "accuracy", "exact_match")
SUBSETS = {"all_missing": "all_missing", "symmetric": "symmetric", "asymmetric": "asymmetric",
           "unilateral": "unilateral", "incisor": "anterior_missing(d1-2)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ref = json.loads((RESULTS / "hard_cases_asym_groupkfold.json").read_text(encoding="utf-8"))["summary"]

    pj = {"proposed": [], "ghorbani": []}
    for k in range(10):
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            pj["proposed"].append(pickle.load(f))
        with open(GHORBANI / f"ghorbani_fold{k}_per_jaw.pkl", "rb") as f:
            pj["ghorbani"].append(pickle.load(f))
    pat = A.arch_patterns(pj["proposed"][0])
    with open(RESULTS / "chai_fold0_per_jaw.pkl", "rb") as f:
        import evaluate_chai_groupkfold as E
        cx = E.eval_metrics.build_complexity_buckets(pickle.load(f), E.load_complexity_all_splits())
    subsets = A.build_subsets(pat, cx)

    rng = np.random.default_rng(args.seed)
    out = {}
    for name, key in SUBSETS.items():
        keys = sorted(subsets[key])
        n_a = len(keys)
        W = np.stack([np.bincount(rng.integers(0, n_a, n_a), minlength=n_a) for _ in range(args.n_boot)])
        out[name] = {}
        for m in pj:
            point, boot = {x: [] for x in METRICS}, {x: [] for x in METRICS}
            for per_jaw in pj[m]:
                conf, ld, td, n, _ = arch_stats(per_jaw, keys)
                em = (np.trace(conf[:, :, :6], axis1=1, axis2=2) == n).astype(float)  # arch fully correct
                p = tooth_metrics_from(conf.sum(0), ld.sum(), td.sum(), n.sum())
                b = tooth_metrics_from(np.einsum("ba,aij->bij", W, conf), W @ ld, W @ td, W @ n)
                p["exact_match"], b["exact_match"] = em.mean(), (W @ em) / W.sum(1)
                for x in METRICS:
                    point[x].append(float(p[x])); boot[x].append(b[x])
            out[name][m] = {}
            for x in METRICS:
                mean = float(np.mean(point[x]))
                r = ref[m][key][x]["mean"]
                assert abs(mean - r) < 1e-6, (name, m, x, mean, r)
                fm = np.mean(np.stack(boot[x]), 0)
                out[name][m][x] = {"mean": mean, "std": float(np.std(point[x], ddof=1)),
                                   "ci": [float(np.percentile(fm, 2.5)), float(np.percentile(fm, 97.5))]}
            print(name, m, " ".join(f"{x[:4]} {out[name][m][x]['mean']:.4f}[{out[name][m][x]['ci'][0]:.3f},{out[name][m][x]['ci'][1]:.3f}]"
                                    for x in METRICS))
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
