"""
Hard-case survey by missing-tooth PATTERN (todo 11-b follow-up, 2026-11-25).

evaluate_hard_cases_groupkfold.py split by missing COUNT and found >=2-missing arches to be easier
than single-missing ones. Hypothesis: what is hard is left/right asymmetry and gaps inside the arch,
not the count. This script enumerates many pattern-based subsets of the >=1-missing test arches and
scores Proposed / image-only+Hungarian / Ghorbani on each (same metric code as Table I, 10 fold
models, mean +/- std over folds, conditional on GT teeth and jaw).

Per arch, the missing digit set of each side (A = tens 1/4, B = tens 2/3; digits 1..6) is derived
from the GT FDI numbers (full arch = 12 teeth, as in eval_metrics.build_missing_count_buckets).

Usage:
    .venv/Scripts/python.exe ResNet/evaluate_hard_cases_asym_groupkfold.py
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
import evaluate_chai_groupkfold as E  # noqa: E402
import evaluate_hard_cases_groupkfold as H  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
OUT = RESULTS / "hard_cases_asym_groupkfold.json"
N_FOLDS = 10
SIDE_TENS = {"upper": (1, 2), "lower": (4, 3)}  # (side A, side B)


def arch_patterns(per_jaw):
    present = {}
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        for n, name in zip(d["y_fdi_number"], d["y_image_name"]):
            present.setdefault((jaw, name), set()).add(int(n))
    pat = {}
    for (jaw, name), fdis in present.items():
        ta, tb = SIDE_TENS[jaw]
        ma = frozenset(x for x in range(1, 7) if ta * 10 + x not in fdis)
        mb = frozenset(x for x in range(1, 7) if tb * 10 + x not in fdis)
        pa = {x for x in range(1, 7) if ta * 10 + x in fdis}
        pb = {x for x in range(1, 7) if tb * 10 + x in fdis}
        # interior gap: a missing digit with a present tooth distal to it on the same side
        gap = any(any(p > m for p in pa) for m in ma) or any(any(p > m for p in pb) for m in mb)
        pat[(jaw, name)] = {"ma": ma, "mb": mb, "n": len(ma) + len(mb), "gap": gap}
    return pat


def build_subsets(pat, cx):
    S = {}

    def add(name, cond):
        S[name] = {k for k, p in pat.items() if p["n"] >= 1 and cond(k, p)}

    add("all_missing", lambda k, p: True)
    add("symmetric", lambda k, p: p["ma"] == p["mb"])
    add("asymmetric", lambda k, p: p["ma"] != p["mb"])
    add("count_imbalanced", lambda k, p: len(p["ma"]) != len(p["mb"]))
    add("count_balanced_but_asym", lambda k, p: len(p["ma"]) == len(p["mb"]) and p["ma"] != p["mb"])
    add("imbalance_ge2", lambda k, p: abs(len(p["ma"]) - len(p["mb"])) >= 2)
    add("unilateral", lambda k, p: (len(p["ma"]) == 0) != (len(p["mb"]) == 0))
    add("interior_gap", lambda k, p: p["gap"])
    add("terminal_only", lambda k, p: not p["gap"])
    add("asym_and_gap", lambda k, p: p["ma"] != p["mb"] and p["gap"])
    add("imbalanced_and_gap", lambda k, p: len(p["ma"]) != len(p["mb"]) and p["gap"])
    add("anterior_missing(d1-2)", lambda k, p: bool((p["ma"] | p["mb"]) & {1, 2}))
    add("central_missing(d1)", lambda k, p: 1 in (p["ma"] | p["mb"]))
    add("ge2_asymmetric", lambda k, p: p["n"] >= 2 and p["ma"] != p["mb"])
    add("ge2_imbalanced", lambda k, p: p["n"] >= 2 and len(p["ma"]) != len(p["mb"]))
    add("ge2_symmetric", lambda k, p: p["n"] >= 2 and p["ma"] == p["mb"])
    add("asym_classII_III", lambda k, p: p["ma"] != p["mb"] and cx.get(k) in (2, 3))
    add("imbalanced_gap_classII_III", lambda k, p: len(p["ma"]) != len(p["mb"]) and p["gap"] and cx.get(k) in (2, 3))
    return S


def main():
    arches = E.load_test_arches()
    complexity_by_image = E.load_complexity_all_splits()
    with open(RESULTS / "chai_fold0_per_jaw.pkl", "rb") as f:
        ref = pickle.load(f)
    pat = arch_patterns(ref)
    cx = E.eval_metrics.build_complexity_buckets(ref, complexity_by_image)
    subsets = build_subsets(pat, cx)

    # missing-pattern census (sorted digit sets per side, side-agnostic)
    census = Counter()
    for p in pat.values():
        if p["n"] >= 1:
            a, b = sorted([tuple(sorted(p["ma"])), tuple(sorted(p["mb"]))])
            census[f"{list(a)}|{list(b)}"] += 1
    print("top missing patterns (side1|side2):")
    for s, c in census.most_common(25):
        print(f"  {s:30s} {c}")
    for s, ks in subsets.items():
        print(f"{s:30s} n_arches={len(ks)}")

    methods = ("proposed", "image_only_h", "ghorbani")
    per_fold = {m: {s: [] for s in subsets} for m in methods}
    for k in range(N_FOLDS):
        pj = {}
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            pj["proposed"] = pickle.load(f)
        with open(H.GHORBANI / f"ghorbani_fold{k}_per_jaw.pkl", "rb") as f:
            pj["ghorbani"] = pickle.load(f)
        pj["image_only_h"] = H.per_jaw_from_probs(np.load(RESULTS / f"probs_image_only_fold{k}.npy"), arches)
        for m in methods:
            for s, ks in subsets.items():
                per_fold[m][s].append(H.score(pj[m], ks) if ks else None)
        print(f"fold {k} done")

    summary, paired = {}, {}
    for m in methods:
        summary[m] = {}
        for s in subsets:
            rows = per_fold[m][s]
            if rows[0] is None:
                continue
            summary[m][s] = {"n_arches": rows[0]["n_arches"], "n_teeth": rows[0]["n_teeth"]}
            for met in H.METRICS:
                v = np.array([r[met] for r in rows], float)
                summary[m][s][met] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "per_fold": v.tolist()}
    for other in ("ghorbani", "image_only_h"):
        paired[other] = {}
        for s in summary["proposed"]:
            paired[other][s] = {}
            for met in ("accuracy", "exact_match"):
                d = np.array(summary["proposed"][s][met]["per_fold"]) - np.array(summary[other][s][met]["per_fold"])
                paired[other][s][met] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)),
                                         "proposed_better": int((d > 0).sum())}

    OUT.write_text(json.dumps({"subsets": {s: len(v) for s, v in subsets.items()},
                               "pattern_census": dict(census.most_common()),
                               "summary": summary, "paired_proposed_minus": paired}, indent=2), encoding="utf-8")

    print(f"\n{'subset':30s} {'n':>5s} | {'Prop acc':>8s} {'ImgH acc':>8s} {'Ghor acc':>8s} | "
          f"{'Prop EM':>7s} {'ImgH EM':>7s} {'Ghor EM':>7s} | d_acc(G) win | d_EM(G) win | d_acc(I) win")
    for s in summary["proposed"]:
        r = {m: summary[m][s] for m in methods}
        pg, pi = paired["ghorbani"][s], paired["image_only_h"][s]
        print(f"{s:30s} {r['proposed']['n_arches']:5d} | "
              + " ".join(f"{r[m]['accuracy']['mean']*100:8.2f}" for m in methods) + " | "
              + " ".join(f"{r[m]['exact_match']['mean']*100:7.2f}" for m in methods)
              + f" | {pg['accuracy']['mean']*100:+6.2f} {pg['accuracy']['proposed_better']:2d}"
              + f" | {pg['exact_match']['mean']*100:+6.2f} {pg['exact_match']['proposed_better']:2d}"
              + f" | {pi['accuracy']['mean']*100:+6.2f} {pi['accuracy']['proposed_better']:2d}")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
