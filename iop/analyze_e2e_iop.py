"""
Analyses of the IOP-Compass END-TO-END results (iop/results/e2e_{model}_fold{k}.json, format in
iop/e2e_common.py) for the new Table I and the comparison items decided 2026-11-26:

  Table I   per-tooth Acc and arch Exact Match (EM) per subset (all / complete_1to6 / missing /
            symmetric / asymmetric / unilateral / incisor), digit-wise accuracy (1-6 / 7 / 8),
            false positives per image, mean +/- std over the 5 folds + PATIENT-level bootstrap 95% CI
            of the fold mean (2,000 resamples, same draw for every fold)
  (1) duplicate rate of the FINAL output (any FDI number given to >= 2 detections in an arch)
  (2) error severity: distribution of #wrong teeth in failed arches, share of arches with <= 1 error
  (3) review scenario: EM when the least-confident x% of arches go to a clinician (counted correct)
  (6) EM / Acc by number of missing teeth among 1-6 (0, 1, 2, 3+)
  (7) paired comparison vs the proposed model: McNemar exact test on arch EM (pooled over folds) and
      bootstrap CI of the EM difference

Usage:  .venv/Scripts/python.exe iop/analyze_e2e_iop.py [--models proposed proposed_raw ghorbani yoon]
Output: iop/results/e2e_analysis.json
"""
import argparse
import json
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from e2e_common import RES, QUADS

SUBSETS = {
    "all": lambda ma, mb: True,
    "complete_1to6": lambda ma, mb: not (ma or mb),
    "missing": lambda ma, mb: bool(ma or mb),
    "symmetric": lambda ma, mb: bool(ma or mb) and ma == mb,
    "asymmetric": lambda ma, mb: bool(ma or mb) and ma != mb,
    "unilateral": lambda ma, mb: (len(ma) == 0) != (len(mb) == 0),
    "incisor": lambda ma, mb: bool((ma | mb) & {1, 2}),
}
REVIEW = (0.0, 0.05, 0.10, 0.20)
B, SEED = 2000, 0


def pattern(key, gt):
    ta, tb = QUADS[key.split("|")[-1]]  # IOP "Patient|jaw", AIHub "split|image|jaw"
    s = set(gt)
    return (frozenset(d for d in range(1, 7) if ta * 10 + d not in s), frozenset(d for d in range(1, 7) if tb * 10 + d not in s))


def load(model):
    out = {}
    for k in range(5):
        p = RES / f"e2e_{model}_fold{k}.json"
        if p.exists():
            out[k] = json.loads(p.read_text(encoding="utf-8"))
    return out


WRONG = 8  # gated-prediction column: wrong tens digit (quadrant) or tooth not detected


def arch_stats(r):
    ok = [p == t for p, t in zip(r["pred"], r["gt"])]
    fa = [f for f in r["final_all"] if f]
    # Table I per-tooth metrics as in the earlier AIHub tables, extended to digits 1-8: the last digit is
    # "gated" by the tens digit (a wrong quadrant or a missed tooth -> WRONG column)
    cm = np.zeros((8, 9))
    ld = td = 0
    for p, t in zip(r["pred"], r["gt"]):
        tens_ok = p != 0 and p // 10 == t // 10
        g = (p % 10 - 1) if tens_ok else WRONG
        cm[t % 10 - 1, g] += 1
        ld += p != 0 and p % 10 == t % 10  # LD as in the earlier tables: last digit right, quadrant ignored
        td += tens_ok
    return {"ok": ok, "em": all(ok), "n_wrong": len(ok) - sum(ok), "dup": len(set(fa)) < len(fa), "fp": r["n_fp"],
            "conf": r["conf"], "digits": [(t % 10, o) for t, o in zip(r["gt"], ok)], "cm": cm, "ld": ld, "td": td}


def cm_metrics(cm):
    """Macro precision / sensitivity / specificity / F1 over the 8 last-digit classes from a gated
    confusion matrix (..., 8, 9); same conventions as sklearn macro with zero_division=0."""
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm[..., :8], axis1=-2, axis2=-1)
    pred = cm[..., :8].sum(-2); true = cm.sum(-1); tot = cm.sum((-2, -1))[..., None]
    fp, fn = pred - tp, true - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(pred > 0, tp / pred, 0.0); sens = np.where(true > 0, tp / true, 0.0)
        f1 = np.where(prec + sens > 0, 2 * prec * sens / (prec + sens), 0.0)
        tn = tot - tp - fp - fn
        spec = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
    return {"prec": prec.mean(-1), "sens": sens.mean(-1), "spec": spec.mean(-1), "f1": f1.mean(-1)}


def fold_metrics(recs, keys):
    st = {k: arch_stats(recs[k]) for k in keys}
    m = {}
    for s, fn in SUBSETS.items():
        ks = [k for k in keys if fn(*pattern(k, recs[k]["gt"]))]
        teeth = [o for k in ks for o in st[k]["ok"]]
        m[f"{s}_acc"] = float(np.mean(teeth)) if teeth else np.nan
        m[f"{s}_em"] = float(np.mean([st[k]["em"] for k in ks])) if ks else np.nan
        m[f"{s}_n"] = len(ks)
        if ks:
            for name, v in cm_metrics(sum(st[k]["cm"] for k in ks)).items():
                m[f"{s}_{name}"] = float(v)
            m[f"{s}_ld"] = sum(st[k]["ld"] for k in ks) / len(teeth)
            m[f"{s}_td"] = sum(st[k]["td"] for k in ks) / len(teeth)
        else:
            for name in ("prec", "sens", "spec", "f1", "ld", "td"):
                m[f"{s}_{name}"] = np.nan
    for name, sel in (("d1_6", lambda d: d <= 6), ("d7", lambda d: d == 7), ("d8", lambda d: d == 8)):
        v = [o for k in keys for d, o in st[k]["digits"] if sel(d)]
        m[f"acc_{name}"] = float(np.mean(v)) if v else np.nan
    m["fp_per_image"] = float(np.mean([st[k]["fp"] for k in keys]))
    m["dup_rate"] = float(np.mean([st[k]["dup"] for k in keys]))
    failed = [st[k]["n_wrong"] for k in keys if not st[k]["em"]]
    m["le1_error_rate"] = float(np.mean([st[k]["n_wrong"] <= 1 for k in keys]))
    for c in (1, 2, 3, 4):
        m[f"failed_share_{c}{'+' if c == 4 else ''}"] = float(np.mean([min(w, 4) == c for w in failed])) if failed else np.nan
    order = sorted(keys, key=lambda k: st[k]["conf"])
    for f in REVIEW:
        rev = set(order[:int(round(f * len(order)))])
        m[f"em_review_{int(f * 100)}"] = float(np.mean([k in rev or st[k]["em"] for k in keys]))
    for c in (0, 1, 2, 3):
        ks = [k for k in keys if min(sum(map(len, pattern(k, recs[k]["gt"]))), 3) == c]
        m[f"em_missing{c}{'+' if c == 3 else ''}"] = float(np.mean([st[k]["em"] for k in ks])) if ks else np.nan
        teeth = [o for k in ks for o in st[k]["ok"]]
        m[f"acc_missing{c}{'+' if c == 3 else ''}"] = float(np.mean(teeth)) if teeth else np.nan
    return m, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["proposed", "proposed_hung", "proposed_raw", "ghorbani", "yoon"])
    ap.add_argument("--out", default="e2e_analysis.json", help="output file name in iop/results/")
    ap.add_argument("--ref", default=None, help="reference model of the paired tests; default archctx if analysed "
                                                "(main model since 2026-11-28), else proposed")
    args = ap.parse_args()
    data = {m: load(m) for m in args.models}
    data = {m: d for m, d in data.items() if d}
    if not data:
        raise SystemExit("no end-to-end results yet")
    folds = sorted(set.intersection(*[set(d) for d in data.values()]))
    print(f"folds common to {list(data)}: {folds}")
    rng = np.random.default_rng(SEED)
    keys = {k: sorted(set.intersection(*[set(data[m][k]) for m in data])) for k in folds}
    # PATIENT-level (cluster) bootstrap, 2026-11-26: the upper and lower arch of a patient are resampled
    # together (cluster = key without the trailing "|jaw"; for AIHub keys "split|image|jaw" each image is
    # its own cluster). W[k] = (B, n_arches) multiplicity of each arch in each resample.
    W = {}
    for k in folds:
        cl = [x.rsplit("|", 1)[0] for x in keys[k]]
        uniq = {c: i for i, c in enumerate(sorted(set(cl)))}
        ci = np.array([uniq[c] for c in cl])
        D = rng.integers(0, len(uniq), size=(B, len(uniq)))
        C = np.zeros((B, len(uniq))); np.add.at(C, (np.repeat(np.arange(B), len(uniq)), D.ravel()), 1)
        W[k] = C[:, ci]
    summary, per_arch = {}, {}
    for m, d in data.items():
        fm, sts = {}, {}
        for k in folds:
            fm[k], sts[k] = fold_metrics(d[k], keys[k])
        per_arch[m] = sts
        names = [n for n in fm[folds[0]] if not n.endswith("_n")]
        res = {}
        for n in names:
            vals = np.array([fm[k][n] for k in folds], float)
            res[n] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(folds) > 1 else 0.0}
        for s in SUBSETS:  # bootstrap CI of the fold mean (all Table I metrics), patient-level resampling
            em_f, acc_f = [], []
            extra = {n: [] for n in ("prec", "sens", "spec", "f1", "ld", "td")}
            for k in folds:
                ks = keys[k]
                inc = np.array([SUBSETS[s](*pattern(x, d[k][x]["gt"])) for x in ks], float)
                em = np.array([sts[k][x]["em"] for x in ks], float)
                nt = np.array([len(sts[k][x]["ok"]) for x in ks], float)
                nc = np.array([sum(sts[k][x]["ok"]) for x in ks], float)
                w = W[k] * inc[None, :]
                with np.errstate(invalid="ignore", divide="ignore"):
                    em_f.append((w * em).sum(1) / w.sum(1))
                    acc_f.append((w * nc).sum(1) / (w * nt).sum(1))
                    cms = np.stack([sts[k][x]["cm"].ravel() for x in ks])          # (A, 72)
                    cmb = (w @ cms).reshape(B, 8, 9)
                    for name, v in cm_metrics(cmb).items():
                        extra[name].append(v)
                    for name in ("ld", "td"):
                        hits = np.array([sts[k][x][name] for x in ks], float)
                        extra[name].append((w * hits).sum(1) / (w * nt).sum(1))
            for kind, arr in (("em", em_f), ("acc", acc_f), *extra.items()):
                bs = np.nanmean(np.vstack(arr), axis=0)
                res[f"{s}_{kind}"]["ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
            res[f"{s}_n"] = int(sum(fm[k][f"{s}_n"] for k in folds))
        summary[m] = res
    # (7) paired vs the reference model (keys "proposed_only_correct" = reference-only, kept for compatibility)
    ref = args.ref or ("archctx" if "archctx" in data else "proposed")
    paired = {}
    if ref in data:
        for m in data:
            if m == ref:
                continue
            a = [per_arch[ref][k][x]["em"] for k in folds for x in keys[k]]
            b = [per_arch[m][k][x]["em"] for k in folds for x in keys[k]]
            n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
            p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            dk = [(W[k] * np.array([per_arch[ref][k][x]["em"] - per_arch[m][k][x]["em"] for x in keys[k]], float)).sum(1)
                  / W[k].sum(1) for k in folds]
            diffs = np.vstack(dk).mean(0)
            paired[m] = {"proposed_only_correct": n10, "other_only_correct": n01, "mcnemar_p": float(p),
                         "em_diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    out = {"folds": folds, "summary": summary, "paired_ref": ref, "paired_vs_proposed": paired}
    (RES / args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    f = lambda r: f"{r['mean'] * 100:6.2f}±{r['std'] * 100:4.2f}"  # noqa: E731
    print(f"\n{'Acc / EM':16s} " + " ".join(f"{m:>27s}" for m in data))
    for s in SUBSETS:
        print(f"{s:16s} " + " ".join(f"{f(summary[m][s + '_acc'])} / {f(summary[m][s + '_em'])}".rjust(27) for m in data))
    for n in ("acc_d1_6", "acc_d7", "acc_d8", "fp_per_image", "dup_rate", "le1_error_rate", "failed_share_1", "failed_share_2",
              "failed_share_3", "failed_share_4+", *[f"em_review_{int(x * 100)}" for x in REVIEW],
              "em_missing0", "em_missing1", "em_missing2", "em_missing3+"):
        print(f"{n:16s} " + " ".join(f"{summary[m][n]['mean'] * (1 if n == 'fp_per_image' else 100):10.2f}".rjust(27) for m in data))
    for m, v in paired.items():
        print(f"{ref} vs {m}: EM-only-correct {v['proposed_only_correct']} vs {v['other_only_correct']}, "
              f"McNemar p={v['mcnemar_p']:.2e}, EM diff 95% CI [{v['em_diff_ci'][0] * 100:.2f}, {v['em_diff_ci'][1] * 100:.2f}]")


if __name__ == "__main__":
    main()
