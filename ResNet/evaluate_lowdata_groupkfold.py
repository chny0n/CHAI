"""
Evaluate the low-data runs of train_chai_lowdata_groupkfold.py (todo 11-d).

For every (fraction, variant, fold) with saved test-set probabilities, per-tooth full-FDI Accuracy
and arch-level Exact-Match are computed on the fixed held-out test set, with and without Hungarian
assignment, on: all arches, >=1-missing arches, asymmetric-missing arches, incisor-missing arches.
Reports mean +/- std over the available folds and paired (proposed - image_only) differences over
folds present for both variants. The 100% row reuses the full-data CV outputs
(results_cv/probs_{image_only,proposed}_fold{k}.npy) for the same folds.

Usage:
    .venv/Scripts/python.exe ResNet/evaluate_lowdata_groupkfold.py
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
import evaluate_hard_cases_asym_groupkfold as A  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
LOW = RESULTS / "lowdata"
OUT = LOW / "lowdata_summary.json"
VARIANTS = ("image_only", "proposed")


def full_data_probs(variant, fold):
    p = RESULTS / f"probs_{variant}_fold{fold}.npy"
    return np.load(p) if p.exists() else None


def score(probs, arches, subsets, hungarian):
    tooth_ok, arch_ok = {}, {}
    off = 0
    for jaw, name, rows in arches:
        pr = probs[off:off + len(rows)]
        off += len(rows)
        preds = E.resolve_arch_chai(pr) if hungarian else pr.argmax(1)
        oks = [int(c) % 6 == int(r["fdi_last_digit"]) - 1 and E.JAW_TENS[jaw][int(c) // 6] == int(r["fdi_number"]) // 10
               for c, r in zip(preds, rows)]
        tooth_ok[(jaw, name)] = oks
        arch_ok[(jaw, name)] = all(oks)
    res = {}
    for s, keys in subsets.items():
        t = [o for k in keys for o in tooth_ok[k]]
        res[s] = {"acc": float(np.mean(t)), "em": float(np.mean([arch_ok[k] for k in keys]))}
    return res


def main():
    arches = E.load_test_arches()
    with open(RESULTS / "chai_fold0_per_jaw.pkl", "rb") as f:
        pat = A.arch_patterns(pickle.load(f))
    subsets = {
        "all": set(pat),
        "missing": {k for k, p in pat.items() if p["n"] >= 1},
        "asymmetric": {k for k, p in pat.items() if p["n"] >= 1 and p["ma"] != p["mb"]},
        "incisor": {k for k, p in pat.items() if p["n"] >= 1 and (p["ma"] | p["mb"]) & {1, 2}},
    }
    runs = {}  # pct -> variant -> fold -> {raw, hung}
    for f in sorted(LOW.glob("probs_*_p*_fold*.npy")):
        stem = f.stem[len("probs_"):]
        variant, rest = stem.rsplit("_p", 1)
        pct, fold = rest.split("_fold")
        runs.setdefault(int(pct), {}).setdefault(variant, {})[int(fold)] = np.load(f)
    folds_used = sorted({k for v in runs.values() for d in v.values() for k in d})
    for variant in VARIANTS:
        for k in folds_used:
            p = full_data_probs(variant, k)
            if p is not None:
                runs.setdefault(100, {}).setdefault(variant, {})[k] = p

    summary = {}
    for pct in sorted(runs):
        summary[pct] = {}
        per = {v: {k: {h: score(p, arches, subsets, h == "hung") for h in ("raw", "hung")}
                   for k, p in runs[pct].get(v, {}).items()} for v in VARIANTS}
        for v in VARIANTS:
            summary[pct][v] = {}
            for h in ("raw", "hung"):
                for s in subsets:
                    for m in ("acc", "em"):
                        xs = np.array([per[v][k][h][s][m] for k in per[v]])
                        if len(xs):
                            summary[pct][v][f"{h}/{s}/{m}"] = {"mean": float(xs.mean()),
                                                               "std": float(xs.std(ddof=1)) if len(xs) > 1 else 0.0,
                                                               "n_folds": int(len(xs))}
        both = sorted(set(per["image_only"]) & set(per["proposed"]))
        summary[pct]["paired"] = {"folds": both}
        for h in ("raw", "hung"):
            for s in subsets:
                for m in ("acc", "em"):
                    d = np.array([per["proposed"][k][h][s][m] - per["image_only"][k][h][s][m] for k in both])
                    if len(d):
                        summary[pct]["paired"][f"{h}/{s}/{m}"] = {"mean": float(d.mean()),
                                                                  "proposed_better": int((d > 0).sum()), "n": int(len(d))}
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for h in ("raw", "hung"):
        print(f"\n### {'argmax (no Hungarian)' if h == 'raw' else 'with Hungarian'} - per-tooth Accuracy % (EM %)")
        print(f"{'data':>5s} {'folds':>6s} | " + " | ".join(f"{s:^29s}" for s in subsets))
        for pct in sorted(summary):
            S = summary[pct]
            cells = []
            for s in subsets:
                io, pr, pd = S["image_only"].get(f"{h}/{s}/acc"), S["proposed"].get(f"{h}/{s}/acc"), S["paired"].get(f"{h}/{s}/acc")
                if io and pr and pd:
                    cells.append(f"I {io['mean']*100:6.2f} P {pr['mean']*100:6.2f} d{pd['mean']*100:+5.2f}({pd['proposed_better']}/{pd['n']})")
                else:
                    cells.append(f"{'-':^29s}")
            print(f"{pct:4d}% {len(S['paired']['folds']):6d} | " + " | ".join(cells))
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
