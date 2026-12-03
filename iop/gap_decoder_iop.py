"""
Gap-aware anatomically ordered assignment (exploratory, 2026-11-29; user idea: predict the empty
positions explicitly). GT crops + GT jaw, archctx probabilities, no retraining of the numbering model.

Gap model: for every pair of teeth that are consecutive along the arch (same angular sort as the ordered
decoder), predict how many anatomical positions are empty between them, g in {0, 1, 2+}, from box
geometry only (normalized frame, lower jaw Y-flipped): centre distance and box sizes relative to the
arch's median tooth size, angular positions, rank along the arch, number of teeth, jaw.
Labels come for free from the GT FDI numbers. Trained per fold on the TRAINING patients only
(HistGradientBoosting, CPU).

Decoder: the DP of decoder_variants_iop.ordered with an added pairwise term
    score = sum_i log p_i(slot_i) + w * sum_i log P_gap(i, i+1 = min(slot_{i+1} - slot_i - 1, 2)).
w is chosen on the VALIDATION patients only (mean per-tooth accuracy, as for the other decoders);
w = 0 is the current ordered assignment. Test folds are reported for every w.
Output: iop/results/gap_decoder.json
Usage:  .venv/Scripts/python.exe iop/gap_decoder_iop.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
from decoder_variants_iop import SLOT_ORDER  # noqa: E402
from evaluate_iop_kfold import hungarian  # noqa: E402
from e2e_common import RES  # noqa: E402

WS = (0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
G = 3  # gap classes 0, 1, 2+


def sort_arch(meta):
    cx = (meta[:, 0] + meta[:, 2]) / 2; cy = (meta[:, 1] + meta[:, 3]) / 2
    theta = np.arctan2(cy.max() + 0.05 - cy, cx - cx.mean())
    return np.argsort(-theta, kind="stable"), theta, cx, cy


def pair_features(meta, jaw):
    """features of consecutive pairs along the arch -> (order, X (n-1, f))"""
    order, theta, cx, cy = sort_arch(meta)
    w = meta[:, 2] - meta[:, 0]; h = meta[:, 3] - meta[:, 1]; size = np.sqrt(np.clip(w * h, 1e-8, None))
    med = np.median(size); n = len(meta)
    X = []
    for r in range(n - 1):
        a, b = order[r], order[r + 1]
        d = np.hypot(cx[b] - cx[a], cy[b] - cy[a])
        X.append([d / med, d / ((size[a] + size[b]) / 2), abs(cx[b] - cx[a]) / med, abs(cy[b] - cy[a]) / med,
                  size[a] / med, size[b] / med, w[a] / med, w[b] / med, theta[a], theta[b], theta[a] - theta[b],
                  r / max(n - 2, 1), n, float(jaw == "upper")])
    return order, np.array(X, float).reshape(-1, 14)


def arches(rows_list):
    a = defaultdict(list)
    for r in rows_list:
        a[(r["patient_id"], r["jaw"])].append(r)
    return a


def meta_of(rs):
    return np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs])


def train_gap_model(train_rows):
    X, y = [], []
    for (_, jaw), rs in arches(train_rows).items():
        if len(rs) < 2:
            continue
        order, F = pair_features(meta_of(rs), jaw)
        slot = [SLOT_ORDER[jaw].index(int(rs[i]["class16"])) for i in order]
        for r in range(len(rs) - 1):
            g = slot[r + 1] - slot[r] - 1
            if g < 0:  # angular order disagrees with anatomy (rare); not a usable label
                continue
            X.append(F[r]); y.append(min(g, G - 1))
    X, y = np.array(X), np.array(y)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(X, y)
    return m, np.bincount(y, minlength=G)


def gap_ordered(p, meta, jaw, gap_logp, w):
    """DP over slots; gap_logp: (n-1, G) log-probabilities for the consecutive sorted pairs"""
    n = len(p)
    if n > 16:
        return hungarian(p)
    order, _, _, _ = sort_arch(meta)
    L = np.log(np.clip(p[order][:, SLOT_ORDER[jaw]], 1e-8, 1))
    jj = np.arange(16)
    gcls = np.clip(jj[None, :] - jj[:, None] - 1, 0, G - 1)  # (prev, cur)
    valid = jj[None, :] > jj[:, None]
    dp = np.full((n, 16), -np.inf); bp = np.zeros((n, 16), int); dp[0] = L[0]
    for i in range(1, n):
        trans = dp[i - 1][:, None] + w * gap_logp[i - 1][gcls]
        trans[~valid] = -np.inf
        bp[i] = trans.argmax(0); dp[i] = trans.max(0) + L[i]
    j = int(np.argmax(dp[-1])); slots = [j]
    for i in range(n - 1, 0, -1):
        j = bp[i, j]; slots.append(j)
    out = np.zeros(n, int); out[order] = np.array(SLOT_ORDER[jaw])[slots[::-1]]
    return out


def evaluate(P, ids, rows, model, ws):
    idx_of = defaultdict(list)
    for i, rid in enumerate(ids):
        idx_of[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
    res = {w: {"ok": 0, "tot": 0, "em": 0, "em_miss": 0} for w in ws}
    n_miss = 0; gap_ok = gap_tot = 0
    for (_, jaw), idx in idx_of.items():
        rs = [rows[ids[i]] for i in idx]; meta = meta_of(rs); y = np.array([int(r["class16"]) for r in rs])
        fd = {int(r["fdi_number"]) for r in rs}
        missing = any(q * 10 + d not in fd for q in {f // 10 for f in fd} for d in range(1, 7))
        n_miss += missing
        if len(rs) >= 2:
            order, F = pair_features(meta, jaw)
            gl = np.log(np.clip(model.predict_proba(F), 1e-6, 1))
            slot = [SLOT_ORDER[jaw].index(int(rs[i]["class16"])) for i in order]
            g = np.array([slot[r + 1] - slot[r] - 1 for r in range(len(rs) - 1)])
            keep = g >= 0; gap_ok += (gl.argmax(1)[keep] == np.minimum(g[keep], G - 1)).sum(); gap_tot += keep.sum()
        else:
            gl = np.zeros((0, G))
        for w in ws:
            cls = gap_ordered(P[idx], meta, jaw, gl, w) if len(rs) >= 2 else P[idx].argmax(1)
            r = res[w]; c = (cls == y)
            r["ok"] += c.sum(); r["tot"] += len(y); r["em"] += c.all(); r["em_miss"] += c.all() and missing
    n = len(idx_of)
    return ({w: {"acc": r["ok"] / r["tot"], "em": r["em"] / n, "em_missing": r["em_miss"] / max(n_miss, 1)} for w, r in res.items()},
            gap_ok / max(gap_tot, 1))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="archctx", help="archctx or archgap (iop/train_iop_archgap.py)")
    variant = ap.parse_args().variant
    if variant == "archgap":
        import train_iop_archgap  # noqa: F401  (patches train_iop_archctx to the archgap inputs/model)
    from val_compare_archctx_iop import arch_val_probs
    rows = T.load_rows()
    per = {s: {w: [] for w in WS} for s in ("val", "test")}
    gap_acc = {"val": [], "test": []}
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k)
        model, counts = train_gap_model(tr)
        Pv, iv = arch_val_probs(variant, k, rows)
        Pt = np.load(RES / f"probs_{variant}_fold{k}.npy"); it = json.loads((RES / f"rows_{variant}_fold{k}.json").read_text())
        for s, (P, ids) in (("val", (Pv, iv)), ("test", (Pt, it))):
            r, ga = evaluate(P, ids, rows, model, WS)
            gap_acc[s].append(ga)
            for w in WS:
                per[s][w].append(r[w])
        print(f"fold {k}: train gap labels 0/1/2+ = {counts.tolist()}, gap-class acc val {gap_acc['val'][-1] * 100:.1f}%, "
              f"val acc w=0 {per['val'][0][-1]['acc'] * 100:.2f} | best-w here "
              + " ".join(f"{w}:{per['val'][w][-1]['acc'] * 100:.2f}" for w in WS), flush=True)
    summ = {s: {str(w): {m: float(np.mean([x[m] for x in per[s][w]])) for m in ("acc", "em", "em_missing")} for w in WS} for s in per}
    chosen = max(WS, key=lambda w: summ["val"][str(w)]["acc"])
    print(f"\n{'w':>5s} | {'val acc':>8s} {'val EM':>7s} {'val EMm':>8s} | {'test acc':>8s} {'test EM':>7s} {'test EMm':>8s}")
    for w in WS:
        v, t = summ["val"][str(w)], summ["test"][str(w)]
        print(f"{w:5.2f} | {v['acc'] * 100:8.2f} {v['em'] * 100:7.2f} {v['em_missing'] * 100:8.2f} | "
              f"{t['acc'] * 100:8.2f} {t['em'] * 100:7.2f} {t['em_missing'] * 100:8.2f}" + ("  <- chosen on val" if w == chosen else ""))
    print(f"gap-class accuracy: val {np.mean(gap_acc['val']) * 100:.1f}%, test {np.mean(gap_acc['test']) * 100:.1f}%")
    (RES / ("gap_decoder.json" if variant == "archctx" else f"gap_decoder_{variant}.json")).write_text(json.dumps({"summary": summ, "chosen_w_on_val": chosen,
                                                      "gap_class_acc": {s: float(np.mean(v)) for s, v in gap_acc.items()}}, indent=1))


if __name__ == "__main__":
    main()
