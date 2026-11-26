"""
Evaluate the IOP-Compass 5-fold runs (iop/train_iop_kfold.py). Conditional on GT teeth and GT jaw,
like the AIHub tables. Every patient is in exactly one test fold, so pooling the 5 test folds covers
the whole dataset once; metrics are reported per fold (mean +/- std over the 5 folds).

Per arch, the 16-class probabilities go through a capacity-1 Hungarian assignment (cost -log p,
same as postprocess.resolve_arch_chai, generalized from 12 to 16 classes); "raw" = independent argmax.

Subsets (missing patterns use digits 1-6 so they match the AIHub definitions):
  all, complete_1to6, missing (>=1 of 1-6), symmetric, asymmetric, unilateral, incisor (1 or 2)
Extra: per-tooth accuracy on digits 1-6 / 7 / 8 only; duplicate rate of raw argmax.

Usage:
    .venv/Scripts/python.exe iop/evaluate_iop_kfold.py [--variant proposed]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IOP_DIR = Path(__file__).resolve().parent
CSV_PATH = IOP_DIR / "csv" / "features_iop.csv"
RES = IOP_DIR / "results"
JAW_TENS = {"upper": (1, 2), "lower": (3, 4)}


def hungarian(p):
    n, c = p.shape
    if n > c:
        return p.argmax(1)
    r, col = linear_sum_assignment(-np.log(np.clip(p, 1e-8, 1.0)))
    out = np.zeros(n, dtype=int); out[r] = col
    return out


def decode(jaw, c):
    return JAW_TENS[jaw][int(c) // 8] * 10 + int(c) % 8 + 1


def patterns(rows):
    present = defaultdict(set)
    for r in rows:
        present[(r["patient_id"], r["jaw"])].add(int(r["fdi_number"]))
    pat = {}
    for (pid, jaw), s in present.items():
        ta, tb = JAW_TENS[jaw]
        ma = frozenset(x for x in range(1, 7) if ta * 10 + x not in s)
        mb = frozenset(x for x in range(1, 7) if tb * 10 + x not in s)
        pat[(pid, jaw)] = (ma, mb)
    return pat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="proposed")
    args = ap.parse_args()
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pat = patterns(rows)
    subsets = {
        "all": lambda ma, mb: True,
        "complete_1to6": lambda ma, mb: not (ma or mb),
        "missing": lambda ma, mb: bool(ma or mb),
        "symmetric": lambda ma, mb: bool(ma or mb) and ma == mb,
        "asymmetric": lambda ma, mb: bool(ma or mb) and ma != mb,
        "unilateral": lambda ma, mb: (len(ma) == 0) != (len(mb) == 0),
        "incisor": lambda ma, mb: bool((ma | mb) & {1, 2}),
    }
    per_fold = []
    for k in range(5):
        baseline = args.variant in ("ghorbani", "yoon")
        if baseline:
            pf = RES / f"{args.variant}_preds_fold{k}.json"
            if not pf.exists():
                continue
            fdi_pred = {int(a): b for a, b in json.loads(pf.read_text(encoding="utf-8")).items()}
            ids = sorted(fdi_pred)
        else:
            pp, rp = RES / f"probs_{args.variant}_fold{k}.npy", RES / f"rows_{args.variant}_fold{k}.json"
            if not pp.exists():
                continue
            probs = np.load(pp); ids = json.loads(rp.read_text(encoding="utf-8"))
        arches = defaultdict(list)
        for i, rid in enumerate(ids):
            r = rows[rid]; arches[(r["patient_id"], r["jaw"])].append((i, r))
        res = {h: {s: {"tooth": [], "arch": []} for s in subsets} for h in ("raw", "hung")}
        digit_ok = {h: {"1-6": [], "7": [], "8": []} for h in ("raw", "hung")}
        dup = 0
        for key, items in arches.items():
            truth = [int(r["fdi_number"]) for _, r in items]
            if baseline:  # final FDI predictions (no raw/Hungarian distinction): same list for both
                pf_list = [fdi_pred[ids[i]] for i, _ in items]
                dup += len({p for p in pf_list if p}) < len([p for p in pf_list if p])
                okl = [p == t for p, t in zip(pf_list, truth)]
                preds_ok = {"raw": okl, "hung": okl}
            else:
                idx = [i for i, _ in items]; P = probs[idx]
                preds = {"raw": P.argmax(1), "hung": hungarian(P)}
                dup += len(set(preds["raw"].tolist())) < len(idx)
                preds_ok = {h: [decode(key[1], c) == t for c, t in zip(pr, truth)] for h, pr in preds.items()}
            for h, ok in preds_ok.items():
                for t, o in zip(truth, ok):
                    digit_ok[h]["1-6" if t % 10 <= 6 else str(t % 10)].append(o)
                for s, fn in subsets.items():
                    if fn(*pat[key]):
                        res[h][s]["tooth"] += ok; res[h][s]["arch"].append(all(ok))
        per_fold.append({"fold": k, "n_arches": len(arches), "raw_dup_rate": dup / len(arches),
                         "subsets": {h: {s: {"acc": float(np.mean(v["tooth"])) if v["tooth"] else None,
                                             "em": float(np.mean(v["arch"])) if v["arch"] else None,
                                             "n_arches": len(v["arch"])} for s, v in res[h].items()} for h in res},
                         "digit_acc": {h: {d: float(np.mean(v)) if v else None for d, v in digit_ok[h].items()} for h in digit_ok}})
    if not per_fold:
        raise SystemExit("no fold results yet")

    def ms(vals):
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    print(f"IOP-Compass {args.variant}: folds {[p['fold'] for p in per_fold]}")
    print(f"{'subset':15s} {'arches':>7s} | {'raw acc':>13s} {'hung acc':>13s} | {'raw EM':>13s} {'hung EM':>13s}")
    summary = {}
    for s in subsets:
        n = sum(p["subsets"]["hung"][s]["n_arches"] for p in per_fold)
        cells = {}
        for h in ("raw", "hung"):
            for m in ("acc", "em"):
                cells[f"{h}_{m}"] = ms([p["subsets"][h][s][m] for p in per_fold])
        summary[s] = {"n_arches_total": n, **{c: {"mean": v[0], "std": v[1]} for c, v in cells.items()}}
        f = lambda c: f"{cells[c][0]*100:6.2f}±{cells[c][1]*100:4.2f}"  # noqa: E731
        print(f"{s:15s} {n:7d} | {f('raw_acc')} {f('hung_acc')} | {f('raw_em')} {f('hung_em')}")
    for h in ("raw", "hung"):
        print(f"digit-wise per-tooth accuracy ({h}): " + "  ".join(
            f"{d}: {ms([p['digit_acc'][h][d] for p in per_fold])[0]*100:.2f}%" for d in ("1-6", "7", "8")))
    print(f"raw argmax duplicate rate: {ms([p['raw_dup_rate'] for p in per_fold])[0]*100:.2f}% of arches")
    (RES / f"summary_{args.variant}.json").write_text(json.dumps({"per_fold": per_fold, "summary": summary}, indent=1),
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
