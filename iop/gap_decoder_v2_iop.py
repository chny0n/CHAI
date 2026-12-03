"""
Gap-aware ordered assignment, version 2 (exploratory, 2026-11-30). Extends iop/gap_decoder_iop.py with
three more geometry-only models (GT crops + GT jaw, archctx or archgap probabilities, no retraining of
the numbering model; all gap models fit per fold on the TRAINING patients only, HistGradientBoosting):

  pair      empty positions between two teeth consecutive along the arch, {0, 1, 2+}; the v1 features
            plus left-right symmetry: estimated midline (between the two most incisal consecutive teeth),
            teeth on the pair's side and on the other side, the pair's rank from the midline, and the
            spacing of the mirror pair on the other side (ratio and difference)            [idea 3]
  end       empty positions beyond each end tooth of the arch, {0, 1, 2+}, e.g. absent third molars:
            size of the end tooth and of the other end tooth, teeth per side, path length   [idea 2]
  interior  number of empty positions strictly inside the arch (between the first and last tooth),
            {0, 1, 2+}, arch-level: the total number of empty positions is 16 - n, so this
            splits it into interior vs end positions                                        [idea 4]

Decoder: exact DP over (first slot, current slot):
    sum log p_i(slot_i) + w_pair * sum log P_pair(gap_i) + w_end * [log P_end(first) + log P_end(last)]
                        + w_int * log P_int(last - first + 1 - n)
All weights 0 = the current ordered assignment. Weights chosen on the VALIDATION patients only (mean
per-tooth accuracy, ties -> higher EM); test reported for the chosen weights and for a few references.
Idea 1 (an image model of the space between two teeth) is iop/gap_image_iop.py (GPU).
Output: iop/results/gap_decoder_v2_{variant}.json
Usage:  .venv/Scripts/python.exe iop/gap_decoder_v2_iop.py [--variant archctx|archgap] [--pair-model geom|image]
"""
import argparse
import itertools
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

G = 3
W_PAIR, W_END, W_INT = (0, 0.25, 0.5, 1.0), (0, 0.25, 0.5, 1.0), (0, 0.25, 0.5, 1.0)


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)


# ---------------------------------------------------------------- geometry
def geometry(meta, jaw):
    """everything the three feature sets need; teeth in angular order along the arch"""
    m = np.asarray(meta, float)[:, :4]; n = len(m)
    cx, cy = (m[:, 0] + m[:, 2]) / 2, (m[:, 1] + m[:, 3]) / 2
    w, h = m[:, 2] - m[:, 0], m[:, 3] - m[:, 1]
    size = np.sqrt(np.clip(w * h, 1e-8, None)); med = np.median(size)
    theta = np.arctan2(cy.max() + 0.05 - cy, cx - cx.mean())
    order = np.argsort(-theta, kind="stable")
    X, Y = cx[order], cy[order]
    d = np.hypot(np.diff(X), np.diff(Y)) if n > 1 else np.zeros(0)
    # midline: between the consecutive pair that is most incisal (smallest mean y in this frame)
    mid = int(np.argmin((Y[:-1] + Y[1:]) / 2)) if n > 1 else 0  # midline lies between rank mid and mid+1
    n_a, n_b = mid + 1, n - mid - 1  # teeth on the first / second side along the order
    return dict(n=n, order=order, theta=theta[order], size=size[order] / med, w=w[order] / med, h=h[order] / med,
                d=d / med, path=np.sum(d) / med, mid=mid, n_a=n_a, n_b=n_b, jaw=float(jaw == "upper"))


def pair_feats(g):
    n, d, mid = g["n"], g["d"], g["mid"]
    rows = []
    for r in range(n - 1):
        side = 0 if r < mid else (1 if r > mid else 2)  # 2 = the midline pair itself
        rank = (mid - r) if side == 0 else (r - mid) if side == 1 else 0  # pairs between it and the midline
        mr = mid + (mid - r) if side == 0 else mid - (r - mid) if side == 1 else r  # mirror pair index
        dm = d[mr] if 0 <= mr < n - 1 else np.nan
        same, other = (g["n_a"], g["n_b"]) if side == 0 else (g["n_b"], g["n_a"]) if side == 1 else (g["n_a"], g["n_b"])
        rows.append([d[r], d[r] / ((g["size"][r] + g["size"][r + 1]) / 2), g["size"][r], g["size"][r + 1],
                     g["w"][r], g["w"][r + 1], g["theta"][r], g["theta"][r + 1], g["theta"][r] - g["theta"][r + 1],
                     r / max(n - 2, 1), n, g["jaw"],
                     side, rank, same, other, same - other, dm, d[r] / dm if dm == dm and dm > 0 else np.nan,
                     d[r] - dm if dm == dm else np.nan])
    return np.array(rows, float).reshape(-1, 20)


def end_feats(g):
    """two rows: the first and the last tooth along the order"""
    n = g["n"]; out = []
    for e, (i, o) in enumerate(((0, n - 1), (n - 1, 0))):
        same, other = (g["n_a"], g["n_b"]) if e == 0 else (g["n_b"], g["n_a"])
        out.append([g["size"][i], g["w"][i], g["h"][i], g["size"][o], g["w"][o], g["size"][i] - g["size"][o],
                    same, other, same - other, n, g["path"], g["jaw"], e])
    return np.array(out, float)


def int_feats(g):
    d = g["d"]
    return np.array([[g["n"], g["n_a"], g["n_b"], abs(g["n_a"] - g["n_b"]), g["path"], g["path"] / max(g["n"] - 1, 1),
                      d.max() if len(d) else 0, np.sum(np.clip(d - 1, 0, None)), np.sum(d > 1.2), np.sum(d > 1.5),
                      g["size"][0], g["size"][-1], g["jaw"]]], float)


def labels(g, slots_sorted):
    s = np.asarray(slots_sorted)
    pair = np.diff(s) - 1
    end = np.array([s[0], 15 - s[-1]])
    interior = s[-1] - s[0] + 1 - g["n"]
    return pair, end, interior


# ---------------------------------------------------------------- data
def arches_of(rows_list):
    a = defaultdict(list)
    for r in rows_list:
        a[(r["patient_id"], r["jaw"])].append(r)
    return a


def meta_of(rs):
    return np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs])


def fit_models(train_rows):
    Xp, yp, Xe, ye, Xi, yi = [], [], [], [], [], []
    for (_, jaw), rs in arches_of(train_rows).items():
        if len(rs) < 2:
            continue
        g = geometry(meta_of(rs), jaw)
        slots = [SLOT_ORDER[jaw].index(int(rs[i]["class16"])) for i in g["order"]]
        pair, end, interior = labels(g, slots)
        if (pair < 0).any():  # angular order disagrees with anatomy (rare) - skip the arch
            continue
        Xp.append(pair_feats(g)); yp.append(np.minimum(pair, G - 1))
        Xe.append(end_feats(g)); ye.append(np.minimum(end, G - 1))
        Xi.append(int_feats(g)); yi.append([min(interior, G - 1)])
    fit = lambda X, y: hgb().fit(np.concatenate(X), np.concatenate(y))
    return {"pair": fit(Xp, yp), "end": fit(Xe, ye), "int": fit(Xi, yi)}


def logp(model, X):
    p = np.zeros((len(X), G))
    if len(X):
        p[:, model.classes_] = model.predict_proba(X)
    return np.log(np.clip(p, 1e-6, 1))


# ---------------------------------------------------------------- decoder
JJ = np.arange(16)
GCLS = np.clip(JJ[None, :] - JJ[:, None] - 1, 0, G - 1)
VALID = JJ[None, :] > JJ[:, None]
ENDC = np.minimum(JJ, G - 1)          # empty slots before slot j at the start
ENDC_LAST = np.minimum(15 - JJ, G - 1)


def decode(L, lp_pair, lp_end, lp_int, wp, we, wi):
    """L: (n, 16) log-probs in slot order for the sorted teeth. Returns sorted slots."""
    n = len(L)
    dp = np.full((16, 16), -np.inf)  # (start, current)
    dp[JJ, JJ] = L[0] + we * lp_end[0][ENDC]
    bps = []
    pair_term = [wp * lp_pair[i][GCLS] for i in range(n - 1)]
    for i in range(1, n):
        trans = dp[:, :, None] + pair_term[i - 1][None]
        trans[:, ~VALID] = -np.inf
        bp = trans.argmax(1); dp = np.take_along_axis(trans, bp[:, None, :], 1)[:, 0] + L[i][None]
        bps.append(bp)
    inter = JJ[None, :] - JJ[:, None] + 1 - n  # (start, last)
    fin = dp + we * lp_end[1][ENDC_LAST][None] + np.where(inter >= 0, wi * lp_int[0][np.clip(inter, 0, G - 1)], -np.inf)
    s, j = np.unravel_index(np.argmax(fin), fin.shape)
    slots = [j]
    for bp in reversed(bps):
        j = bp[s, j]; slots.append(j)
    return slots[::-1]


def prepare(P, ids, rows, models, pair_override=None):
    idx_of = defaultdict(list)
    for i, rid in enumerate(ids):
        idx_of[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
    out = []
    for key, idx in idx_of.items():
        jaw = key[1]; rs = [rows[ids[i]] for i in idx]; meta = meta_of(rs)
        y = np.array([int(r["class16"]) for r in rs])
        fd = {int(r["fdi_number"]) for r in rs}
        missing = any(q * 10 + dd not in fd for q in {f // 10 for f in fd} for dd in range(1, 7))
        if len(rs) < 2 or len(rs) > 16:
            out.append(dict(single=True, P=P[idx], y=y, missing=missing)); continue
        g = geometry(meta, jaw)
        L = np.log(np.clip(P[idx][g["order"]][:, SLOT_ORDER[jaw]], 1e-8, 1))
        lpp = pair_override(key, g) if pair_override else logp(models["pair"], pair_feats(g))
        out.append(dict(single=False, L=L, lpp=lpp, lpe=logp(models["end"], end_feats(g)),
                        lpi=logp(models["int"], int_feats(g)), order=g["order"], slot_cls=np.array(SLOT_ORDER[jaw]),
                        y=y, missing=missing, g=g))
    return out


def score(arches, wp, we, wi):
    ok = tot = em = emm = nm = 0
    for a in arches:
        if a["single"]:
            cls = hungarian(a["P"]) if len(a["y"]) > 16 else a["P"].argmax(1)
        else:
            s = decode(a["L"], a["lpp"], a["lpe"], a["lpi"], wp, we, wi)
            cls = np.zeros(len(a["y"]), int); cls[a["order"]] = a["slot_cls"][s]
        c = cls == a["y"]
        ok += c.sum(); tot += len(c); em += c.all(); nm += a["missing"]; emm += c.all() and a["missing"]
    return dict(acc=ok / tot, em=em / len(arches), em_missing=emm / max(nm, 1))


def recalls(arches, rows_dummy=None):
    """recall of the 1 / 2+ classes of the pair, end and interior models (argmax), pooled"""
    conf = {k: np.zeros((G, G), int) for k in ("pair", "end", "int")}
    for a in arches:
        if a["single"]:
            continue
        slots = [list(a["slot_cls"]).index(c) for c in a["y"][a["order"]]]
        pair, end, interior = labels(a["g"], slots)
        if (pair < 0).any():
            continue
        for k, lp, t in (("pair", a["lpp"], pair), ("end", a["lpe"], end), ("int", a["lpi"], [interior])):
            for pr, tt in zip(lp.argmax(1), np.minimum(t, G - 1)):
                conf[k][tt, pr] += 1
    return {k: (c.diagonal() / np.maximum(c.sum(1), 1)).round(3).tolist() for k, c in conf.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="archctx")
    ap.add_argument("--pair-model", default="geom", choices=["geom", "image"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    if args.variant == "archgap":
        import train_iop_archgap  # noqa: F401
    from val_compare_archctx_iop import arch_val_probs
    pair_override = None
    if args.pair_model == "image":
        from gap_image_iop import load_pair_logp
        pair_override = load_pair_logp
    rows = T.load_rows()
    combos = list(itertools.product(W_PAIR, W_END, W_INT))
    per = {s: {c: [] for c in combos} for s in ("val", "test")}
    rec = {"val": [], "test": []}
    for k in args.folds:
        tr, _, _ = T.split_fold(rows, k)
        models = fit_models(tr)
        Pv, iv = arch_val_probs(args.variant, k, rows)
        Pt = np.load(RES / f"probs_{args.variant}_fold{k}.npy"); it = json.loads((RES / f"rows_{args.variant}_fold{k}.json").read_text())
        po = (lambda key, g, k=k: pair_override(k, key, g)) if pair_override else None
        for s, (P, ids) in (("val", (Pv, iv)), ("test", (Pt, it))):
            arches = prepare(P, ids, rows, models, po)
            rec[s].append(recalls(arches))
            for c in combos:
                per[s][c].append(score(arches, *c))
        print(f"fold {k}: val acc base {per['val'][(0, 0, 0)][-1]['acc'] * 100:.2f}  recalls(val) {rec['val'][-1]}", flush=True)
    mean = lambda lst: {m: float(np.mean([x[m] for x in lst])) for m in ("acc", "em", "em_missing")}
    summ = {s: {c: mean(per[s][c]) for c in combos} for s in per}
    chosen = max(combos, key=lambda c: (round(summ["val"][c]["acc"], 6), summ["val"][c]["em"]))
    show = [(0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), chosen]
    print(f"\n{'w_pair,w_end,w_int':>20s} | {'val acc':>8s} {'val EM':>7s} {'val EMm':>8s} | {'test acc':>8s} {'test EM':>7s} {'test EMm':>8s}")
    for c in dict.fromkeys(show):
        v, t = summ["val"][c], summ["test"][c]
        print(f"{str(c):>20s} | {v['acc'] * 100:8.2f} {v['em'] * 100:7.2f} {v['em_missing'] * 100:8.2f} | "
              f"{t['acc'] * 100:8.2f} {t['em'] * 100:7.2f} {t['em_missing'] * 100:8.2f}" + ("  <- chosen on val" if c == chosen else ""))
    print("per-fold test EM base -> chosen:", " ".join(f"{a['em'] * 100:.1f}->{b['em'] * 100:.1f}"
                                                     for a, b in zip(per["test"][(0, 0, 0)], per["test"][chosen])))
    avg_rec = {m: np.mean([r[m] for r in rec["test"]], 0).round(3).tolist() for m in ("pair", "end", "int")}
    print("test recall per class 0/1/2+:", avg_rec)
    tag = args.variant + ("" if args.pair_model == "geom" else "_imgpair") + ("" if args.folds == [0, 1, 2, 3, 4] else "_folds" + "".join(map(str, args.folds)))
    (RES / f"gap_decoder_v2_{tag}.json").write_text(json.dumps(
        {"summary": {s: {str(c): v for c, v in d.items()} for s, d in summ.items()}, "chosen_on_val": list(chosen),
         "test_per_fold_chosen": per["test"][chosen], "test_per_fold_base": per["test"][(0, 0, 0)], "test_recall": avg_rec}, indent=1))


if __name__ == "__main__":
    main()
