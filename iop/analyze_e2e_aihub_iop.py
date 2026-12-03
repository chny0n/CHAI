"""
Table III analysis (AIHub external test, END TO END) - memory-light sibling of iop/analyze_e2e_iop.py
(2026-12-02: that script keeps a (2000 x n_arches) bootstrap weight matrix per fold and all per-arch dicts, which
runs out of memory on AIHub's 71,520 arches x 5 folds, and it has no Class II+III subset).

Same per-arch scoring and metric definitions as Table I (arch_stats / cm_metrics / pattern are imported from
analyze_e2e_iop.py, unchanged). Differences:
  - processed fold by fold; per-arch stats are reduced to arrays right away
  - bootstrap: 2,000 IMAGE-level resamples (every AIHub image holds one arch, so it is its own cluster), drawn in
    chunks of 100 with one seeded generator per fold, the same draws for every model
  - subsets: all / missing / asymmetric (pattern of teeth 1-6, as in Table I) / class23 (Class II or III arches,
    results/aihub_complexity.json)
  - AIHub labels teeth 1-6 only: unlabeled detections count as false positives (n_fp), as in e2e_aihub_iop.py

Inputs : results/e2e_aihub_{model}_fold{k}.json for --models (default aihub_mainrp_old aihub_ghorbani aihub_yoon_nms;
         missing models are skipped)
Output : results/e2e_analysis_aihub.json  {folds, summary, paired_ref, paired_vs_proposed}  (Table I format)
Usage  : .venv/Scripts/python.exe iop/analyze_e2e_aihub_iop.py [--models ...] [--ref aihub_mainrp_old] [--B 2000]
"""
import argparse
import json

import numpy as np
from scipy.stats import binomtest

from analyze_e2e_iop import arch_stats, cm_metrics, pattern
from e2e_common import RES

SUBSETS = {
    "all": lambda ma, mb, cx: True,
    "missing": lambda ma, mb, cx: bool(ma or mb),
    "asymmetric": lambda ma, mb, cx: bool(ma or mb) and ma != mb,
    "class23": lambda ma, mb, cx: cx in (2, 3),
}
CM_NAMES = ("prec", "sens", "spec", "f1")
CHUNK, SEED = 100, 0


def load_fold(model, k):
    p = RES / f"e2e_{model}_fold{k}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def arrays(recs, keys, cx):
    """Per-arch arrays for one model and fold (keys in a fixed order)."""
    n = len(keys)
    A = {"em": np.zeros(n), "nt": np.zeros(n), "nc": np.zeros(n), "ld": np.zeros(n), "td": np.zeros(n),
         "fp": np.zeros(n), "dup": np.zeros(n), "le1": np.zeros(n), "conf": np.zeros(n),
         "cm": np.zeros((n, 72), np.float32), "inc": {s: np.zeros(n, bool) for s in SUBSETS}}
    for i, key in enumerate(keys):
        r = recs[key]
        st = arch_stats(r)
        A["em"][i] = st["em"]; A["nt"][i] = len(st["ok"]); A["nc"][i] = sum(st["ok"])
        A["ld"][i] = st["ld"]; A["td"][i] = st["td"]; A["fp"][i] = st["fp"]; A["dup"][i] = st["dup"]
        A["le1"][i] = st["n_wrong"] <= 1; A["conf"][i] = st["conf"]; A["cm"][i] = st["cm"].ravel()
        ma, mb = pattern(key, r["gt"])
        for s, fn in SUBSETS.items():
            A["inc"][s][i] = fn(ma, mb, cx.get(key))
    return A


def weighted(A, s, w):
    """Table metrics of subset s under arch weights w (shape (..., n)); w = ones gives the plain fold value."""
    w = w * A["inc"][s]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"em": (w * A["em"]).sum(-1) / w.sum(-1), "acc": (w * A["nc"]).sum(-1) / (w * A["nt"]).sum(-1),
               "ld": (w * A["ld"]).sum(-1) / (w * A["nt"]).sum(-1), "td": (w * A["td"]).sum(-1) / (w * A["nt"]).sum(-1)}
        cm = (w @ A["cm"]).reshape(*w.shape[:-1], 8, 9)
        out.update({k: v for k, v in cm_metrics(cm).items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["aihub_mainrp_old", "aihub_ghorbani", "aihub_yoon_nms"])
    ap.add_argument("--ref", default="aihub_mainrp_old")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default="e2e_analysis_aihub.json")
    args = ap.parse_args()
    cx = json.loads((RES / "aihub_complexity.json").read_text(encoding="utf-8"))
    models = [m for m in args.models if all((RES / f"e2e_{m}_fold{k}.json").exists() for k in range(5))]
    print("models with all five folds:", models)
    if not models:
        raise SystemExit("no complete AIHub end-to-end results yet")
    folds = list(range(5))
    point = {m: {} for m in models}                      # point[m][k] = {name: value}
    boot = {m: {} for m in models}                       # boot[m][(s, metric)] = list over folds of (B,) arrays
    em_arch = {m: [] for m in models}                    # pooled per-arch EM for McNemar
    diff_boot = {m: [] for m in models if m != args.ref}  # per-fold (B,) EM differences vs ref
    n_sub = {s: 0 for s in SUBSETS}
    for k in folds:
        recs = {m: load_fold(m, k) for m in models}
        keys = sorted(set.intersection(*[set(r) for r in recs.values()]))
        A = {m: arrays(recs[m], keys, cx) for m in models}
        del recs
        n = len(keys)
        print(f"fold {k}: {n} arches")
        if k == 0:  # every fold model is applied to the same AIHub arches -> n = arches, not arches x folds
            for s in SUBSETS:
                n_sub[s] = int(A[models[0]]["inc"][s].sum())
        for m in models:
            p = {}
            for s in SUBSETS:
                for name, v in weighted(A[m], s, np.ones(n)).items():
                    p[f"{s}_{name}"] = float(v)
            p["fp_per_image"] = float(A[m]["fp"].mean()); p["dup_rate"] = float(A[m]["dup"].mean())
            p["le1_error_rate"] = float(A[m]["le1"].mean())
            order = np.argsort(A[m]["conf"], kind="stable")
            for f in (0.05, 0.10, 0.20):
                ok = A[m]["em"].copy(); ok[order[:int(round(f * n))]] = 1
                p[f"em_review_{int(f * 100)}"] = float(ok.mean())
            point[m][k] = p
            em_arch[m].extend(A[m]["em"].astype(bool).tolist())
        rng = np.random.default_rng([SEED, k])
        acc = {m: {} for m in models}; dif = {m: [] for m in diff_boot}
        for c0 in range(0, args.B, CHUNK):
            b = min(CHUNK, args.B - c0)
            idx = rng.integers(0, n, size=(b, n))
            W = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float32)
            for m in models:
                for s in SUBSETS:
                    for name, v in weighted(A[m], s, W).items():
                        acc[m].setdefault((s, name), []).append(np.asarray(v))
            for m in dif:
                dif[m].append((W * (A[args.ref]["em"] - A[m]["em"])).sum(1) / W.sum(1))
        for m in models:
            for key, parts in acc[m].items():
                boot[m].setdefault(key, []).append(np.concatenate(parts))
        for m in dif:
            diff_boot[m].append(np.concatenate(dif[m]))
        del A
    summary = {}
    for m in models:
        res = {}
        for name in point[m][0]:
            vals = np.array([point[m][k][name] for k in folds], float)
            res[name] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1))}
        for (s, name), arrs in boot[m].items():
            bs = np.nanmean(np.vstack(arrs), axis=0)
            res[f"{s}_{name}"]["ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        for s in SUBSETS:
            res[f"{s}_n"] = n_sub[s]
        summary[m] = res
    paired = {}
    if args.ref in models:
        a = em_arch[args.ref]
        for m in diff_boot:
            b = em_arch[m]
            n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
            p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            d = np.vstack(diff_boot[m]).mean(0)
            paired[m] = {"proposed_only_correct": n10, "other_only_correct": n01, "mcnemar_p": float(p),
                         "em_diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    out = {"folds": folds, "summary": summary, "paired_ref": args.ref, "paired_vs_proposed": paired}
    (RES / args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda r: f"{r['mean'] * 100:6.2f}±{r['std'] * 100:4.2f}"  # noqa: E731
    print(f"\n{'Acc / EM':12s} " + " ".join(f"{m:>28s}" for m in models))
    for s in SUBSETS:
        print(f"{s:12s} " + " ".join(f"{f(summary[m][s + '_acc'])} / {f(summary[m][s + '_em'])}".rjust(28) for m in models)
              + f"   n={n_sub[s]}")
    for name in ("fp_per_image", "dup_rate", "le1_error_rate", "em_review_20"):
        print(f"{name:12s} " + " ".join(f"{summary[m][name]['mean'] * (1 if name == 'fp_per_image' else 100):10.3f}".rjust(28)
                                        for m in models))
    for m, v in paired.items():
        print(f"{args.ref} vs {m}: EM-only-correct {v['proposed_only_correct']} vs {v['other_only_correct']}, "
              f"McNemar p={v['mcnemar_p']:.2e}, EM diff 95% CI [{v['em_diff_ci'][0] * 100:.2f}, {v['em_diff_ci'][1] * 100:.2f}]")
    print(f"saved {RES / args.out}")


if __name__ == "__main__":
    main()
