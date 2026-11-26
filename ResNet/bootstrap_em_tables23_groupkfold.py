"""
Exact-Match columns for Tables II and III (2026-11-26), same arch-level bootstrap procedure as
bootstrap_chai_groupkfold.py (2,000 resamples, same draw for all 10 folds, CI of the fold mean):

  Table II  (missing-tooth subset): arch-level missing-pattern Exact-Match = fraction of arches whose
            set of positions left unlabeled equals the true set of missing positions (fp = fn = 0).
  Table III (malocclusion Class II+III): arch-level numbering Exact-Match = every tooth's full FDI
            number correct.

Proposed and Ghorbani (10 GroupKFold fold models each).

Usage:
    .venv/Scripts/python.exe ResNet/bootstrap_em_tables23_groupkfold.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
from bootstrap_chai_groupkfold import arch_stats  # noqa: E402
import evaluate_chai_groupkfold as E  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
GHORBANI = TOOTH_DIR.parent / "comparison" / "ghorbani" / "results_cv"
OUT = RESULTS / "em_tables23_groupkfold.json"
N_BOOT, SEED = 2000, 0


def main():
    pj = {"proposed": [], "ghorbani": []}
    for k in range(10):
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            pj["proposed"].append(pickle.load(f))
        with open(GHORBANI / f"ghorbani_fold{k}_per_jaw.pkl", "rb") as f:
            pj["ghorbani"].append(pickle.load(f))
    first = pj["proposed"][0]
    miss = E.eval_metrics.build_missing_count_buckets(first)
    cx = E.eval_metrics.build_complexity_buckets(first, E.load_complexity_all_splits(), merge_classes={2, 3})
    subsets = {"table2_missing": sorted(k for k, v in miss.items() if v >= 1),
               "table3_malocclusion": sorted(k for k, v in cx.items() if v == "II+III")}

    rng = np.random.default_rng(SEED)
    out = {}
    for name, keys in subsets.items():
        n_a = len(keys)
        W = np.stack([np.bincount(rng.integers(0, n_a, n_a), minlength=n_a) for _ in range(N_BOOT)])
        out[name] = {"n_arches": n_a}
        for m in pj:
            pts, boots = [], []
            for per_jaw in pj[m]:
                conf, ld, td, n, recog = arch_stats(per_jaw, keys)
                if name == "table2_missing":
                    em = ((recog[:, 1] == 0) & (recog[:, 2] == 0)).astype(float)
                else:
                    em = (np.trace(conf[:, :, :6], axis1=1, axis2=2) == n).astype(float)
                pts.append(em.mean())
                boots.append((W @ em) / W.sum(1))
            fm = np.mean(np.stack(boots), 0)
            out[name][m] = {"mean": float(np.mean(pts)), "std": float(np.std(pts, ddof=1)),
                            "ci": [float(np.percentile(fm, 2.5)), float(np.percentile(fm, 97.5))],
                            "per_fold": [float(x) for x in pts]}
            r = out[name][m]
            print(f"{name:20s} n={n_a:5d} {m:9s} EM {r['mean']:.4f} ± {r['std']:.4f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]")
        d = np.array(out[name]["proposed"]["per_fold"]) - np.array(out[name]["ghorbani"]["per_fold"])
        out[name]["paired_diff"] = {"mean": float(d.mean()), "proposed_better": int((d > 0).sum())}
        print(f"  proposed - ghorbani: {d.mean()*100:+.2f}pp ({int((d > 0).sum())}/10)")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
