"""
Sibling of analyze_e2e_aihub_iop.py (2026-12-03). AIHub labels teeth 1-6 only, so last-digit classes 7 and 8 have no
ground-truth teeth; the Table I macro average over all eight classes then adds two zero-sensitivity classes and
pulls Precision / Sensitivity / F1 down by about a quarter. Here the macro average runs over the six labeled classes
(1-6). On IOP-Compass every class has support, so the definition is unchanged there.

Everything else is identical: the analysis of analyze_e2e_aihub_iop.py is run with cm_metrics replaced.
Also writes per-fold-model exact McNemar tests (each fold model on all 71,520 images, so the pooled test of the parent
script counts every image five times) with log10 p, since p underflows to 0 in double precision.

Output : results/e2e_analysis_aihub_d6.json (+ results/e2e_aihub_mcnemar_perfold.json)
Usage  : .venv/Scripts/python.exe iop/analyze_e2e_aihub_d6_iop.py [--models ...] [--B 2000]
"""
import json
import math
import sys

import numpy as np
from scipy.stats import binom

import analyze_e2e_aihub_iop as base
from analyze_e2e_iop import arch_stats
from e2e_common import RES

LABELED = 6


def cm_metrics_d6(cm):
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm[..., :8], axis1=-2, axis2=-1)
    pred = cm[..., :8].sum(-2); true = cm.sum(-1); tot = cm.sum((-2, -1))[..., None]
    fp, fn = pred - tp, true - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(pred > 0, tp / pred, 0.0); sens = np.where(true > 0, tp / true, 0.0)
        f1 = np.where(prec + sens > 0, 2 * prec * sens / (prec + sens), 0.0)
        tn = tot - tp - fp - fn
        spec = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
    k = slice(0, LABELED)
    return {"prec": prec[..., k].mean(-1), "sens": sens[..., k].mean(-1), "spec": spec[..., k].mean(-1),
            "f1": f1[..., k].mean(-1)}


def log10_exact_mcnemar(n10, n01):
    """log10 of the two-sided exact McNemar p (binomial, p = 0.5), capped at log10(1)."""
    n, k = n10 + n01, min(n10, n01)
    if n == 0:
        return 0.0
    return min(0.0, (binom.logcdf(k, n, 0.5) + math.log(2)) / math.log(10))


def perfold_mcnemar(models, ref):
    out = {}
    for f in range(5):
        em = {}
        for m in models:
            recs = json.loads((RES / f"e2e_{m}_fold{f}.json").read_text(encoding="utf-8"))
            recs = recs.get("records", recs) if isinstance(recs, dict) and "records" in recs else recs
            em[m] = {k: bool(arch_stats(r)["em"]) for k, r in recs.items()}
            del recs
        keys = sorted(em[ref])
        for m in models:
            if m == ref:
                continue
            n10 = sum(em[ref][k] and not em[m][k] for k in keys)
            n01 = sum(em[m][k] and not em[ref][k] for k in keys)
            out.setdefault(m, []).append({"fold": f, "n": len(keys), "proposed_only_correct": n10,
                                          "other_only_correct": n01, "log10_p": log10_exact_mcnemar(n10, n01)})
            print(f"fold {f} {ref} vs {m}: {n10} vs {n01}, log10 p = {out[m][-1]['log10_p']:.1f}", flush=True)
    return out


if __name__ == "__main__":
    base.cm_metrics = cm_metrics_d6
    if "--out" not in sys.argv:
        sys.argv += ["--out", "e2e_analysis_aihub_d6.json"]
    base.main()
    models = ["aihub_mainrp_old", "aihub_ghorbani", "aihub_yoon_nms"]
    if "--models" in sys.argv:
        i = sys.argv.index("--models") + 1
        models = []
        while i < len(sys.argv) and not sys.argv[i].startswith("--"):
            models.append(sys.argv[i]); i += 1
    res = perfold_mcnemar(models, models[0])
    (RES / "e2e_aihub_mcnemar_perfold.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved e2e_aihub_mcnemar_perfold.json")
