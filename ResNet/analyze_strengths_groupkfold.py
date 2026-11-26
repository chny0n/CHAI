"""
Where does the proposed model's advantage over Ghorbani et al. show? (2026-11-26)
CPU-only analyses from the saved per-fold per_jaw pickles (no inference):

 A. Arch-level Exact-Match and per-tooth error rate on: full test set, missing-tooth subset,
    malocclusion (Class II+III), Class III, and missing-pattern subsets.
 B. Missing-tooth recognition (Table II metrics) by missing pattern.
 C. Duplicate FDI numbers in each model's final output (per arch).
 D. Mechanism check for Ghorbani: it splits each arch at the MEDIAN tooth x-center
    (comparison/ghorbani/evaluate.py resolve_duplicates_for_image). Using GT boxes, flag arches
    where that median split does not reproduce the true left/right partition, and score both
    models separately on flagged / unflagged arches.

All numbers: mean over the 10 fold models (std over folds where shown).

Usage:
    .venv/Scripts/python.exe ResNet/analyze_strengths_groupkfold.py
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
import evaluate_hard_cases_asym_groupkfold as A  # noqa: E402

RESULTS = TOOTH_DIR / "results_cv"
GHORBANI = TOOTH_DIR.parent / "comparison" / "ghorbani" / "results_cv"
OUT = RESULTS / "strengths_groupkfold.json"


def per_arch(per_jaw, with_conf=False):
    """(jaw, name) -> list of (true_fdi, pred_fdi[, conf]) ; pred_fdi = tens*10+digit (tens 0 = undetected);
    conf = the model's probability for its final assigned class (0 for undetected teeth)."""
    out = {}
    for jaw in ("lower", "upper"):
        d = per_jaw[jaw]
        for p, tp, n, name, pr in zip(d["y_pred"], d["y_tens_pred"], d["y_fdi_number"], d["y_image_name"], d["prob"]):
            item = (int(n), int(tp) * 10 + int(p) + 1)
            out.setdefault((jaw, name), []).append(item + (float(max(pr)),) if with_conf else item)
    return out


def error_quality(pa, keys):
    """A3: per failed arch, number of wrong teeth; per wrong tooth, error type."""
    wrong_per_fail, types = [], Counter()
    for k in keys:
        errs = [(t, p) for t, p, *_ in pa[k] if t != p]
        if not errs:
            continue
        wrong_per_fail.append(len(errs))
        for t, p in errs:
            if p // 10 == 0:
                types["undetected"] += 1
            elif p // 10 == t // 10 and abs(p % 10 - t % 10) == 1:
                types["adjacent_same_quadrant"] += 1
            elif p // 10 == t // 10:
                types["nonadjacent_same_quadrant"] += 1
            elif p % 10 == t % 10:
                types["left_right_mirror"] += 1
            else:
                types["other_quadrant_other_digit"] += 1
    w = np.array(wrong_per_fail) if wrong_per_fail else np.zeros(1)
    n_err = sum(types.values())
    return {"n_failed_arches": len(wrong_per_fail), "mean_wrong_per_failed_arch": float(w.mean()),
            "share_failed_with_1_wrong": float((w == 1).mean()), "share_failed_with_ge3_wrong": float((w >= 3).mean()),
            "error_types": {t: c / n_err for t, c in types.items()} if n_err else {}}


def review_curve(pa, keys, fracs=(0.01, 0.02, 0.05, 0.10, 0.20)):
    """A4: rank arches by their least-confident tooth; 'review' the lowest fraction.
    Returns, per fraction, share of failed arches caught and EM of the arches left unreviewed."""
    keys = list(keys)
    conf = np.array([min(c for *_, c in pa[k]) for k in keys])
    fail = np.array([any(t != p for t, p, _ in pa[k]) for k in keys])
    order = np.argsort(conf, kind="stable")
    out = {}
    for f in fracs:
        n_rev = int(round(len(keys) * f))
        rev = np.zeros(len(keys), bool); rev[order[:n_rev]] = True
        out[f] = {"caught_share": float(fail[rev].sum() / max(1, fail.sum())),
                  "em_unreviewed": float(1 - fail[~rev].mean())}
    return out


def tooth_arch_scores(pa, keys):
    teeth = [t == p for k in keys for t, p, *_ in pa[k]]
    em = [all(t == p for t, p, *_ in pa[k]) for k in keys]
    return float(np.mean(teeth)), float(np.mean(em))


def recog(pa, keys):
    tp = fp = fn = tn = 0
    for k in keys:
        jaw = k[0]
        true = {t for t, *_ in pa[k]}
        pred = {p for _, p, *_ in pa[k] if p // 10 != 0}
        for tens in E.JAW_TENS[jaw]:
            for dgt in range(1, 7):
                pos = tens * 10 + dgt
                gm, pm = pos not in true, pos not in pred
                tp += gm and pm; fp += (not gm) and pm; fn += gm and not pm; tn += (not gm) and not pm
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def dup_rate(pa, keys):
    n = 0
    for k in keys:
        preds = [p for _, p, *_ in pa[k] if p // 10 != 0]
        n += len(preds) != len(set(preds))
    return n / len(keys)


def median_split_flags(arches):
    """True where the median-x split of GT tooth centers != the true left/right partition."""
    flags = {}
    for jaw, name, rows in arches:
        xc = np.array([(float(r["x1"]) + float(r["x2"])) / 2 for r in rows])
        tens = np.array([int(r["fdi_number"]) // 10 for r in rows])
        side_true = (tens == E.JAW_TENS[jaw][1]).astype(int)
        side_med = (xc >= np.median(xc)).astype(int)
        flags[(jaw, name)] = not (np.array_equal(side_true, side_med) or np.array_equal(side_true, 1 - side_med))
    return flags


def main():
    arches = E.load_test_arches()
    cplx = E.load_complexity_all_splits()
    pa = {"proposed": [], "ghorbani": []}
    for k in range(10):
        with open(RESULTS / f"chai_fold{k}_per_jaw.pkl", "rb") as f:
            ref = pickle.load(f)
            pa["proposed"].append(per_arch(ref, True))
        with open(GHORBANI / f"ghorbani_fold{k}_per_jaw.pkl", "rb") as f:
            pa["ghorbani"].append(per_arch(pickle.load(f), True))
        if k == 0:
            ref0 = ref
    pat = A.arch_patterns(ref0)
    cx = E.eval_metrics.build_complexity_buckets(ref0, cplx)
    flags = median_split_flags(arches)

    allk = set(pat)
    S = {
        "full_test": allk,
        "complete_arch": {k for k in allk if pat[k]["n"] == 0},
        "missing": {k for k in allk if pat[k]["n"] >= 1},
        "malocclusion_II_III": {k for k in allk if cx.get(k) in (2, 3)},
        "class_III": {k for k in allk if cx.get(k) == 3},
        "symmetric": {k for k in allk if pat[k]["n"] >= 1 and pat[k]["ma"] == pat[k]["mb"]},
        "asymmetric": {k for k in allk if pat[k]["n"] >= 1 and pat[k]["ma"] != pat[k]["mb"]},
        "unilateral": {k for k in allk if pat[k]["n"] >= 1 and (len(pat[k]["ma"]) == 0) != (len(pat[k]["mb"]) == 0)},
        "incisor": {k for k in allk if pat[k]["n"] >= 1 and (pat[k]["ma"] | pat[k]["mb"]) & {1, 2}},
        "median_split_wrong": {k for k in allk if flags[k]},
        "median_split_ok": {k for k in allk if not flags[k]},
        "median_split_wrong_missing": {k for k in allk if flags[k] and pat[k]["n"] >= 1},
        "median_split_wrong_complete": {k for k in allk if flags[k] and pat[k]["n"] == 0},
    }
    res = {"n_arches": {s: len(v) for s, v in S.items()}}
    print("subset sizes:", res["n_arches"])

    # A + C
    res["A_tooth_em_dup"] = {}
    print(f"\n{'subset':28s} {'n':>5s} | {'acc P':>7s} {'acc G':>7s} {'err ratio G/P':>13s} | {'EM P':>6s} {'EM G':>6s} | {'dup P':>6s} {'dup G':>6s}")
    for s, keys in S.items():
        if not keys:
            continue
        r = {}
        for m in pa:
            acc, em, dup = zip(*[(*tooth_arch_scores(p, keys), dup_rate(p, keys)) for p in pa[m]])
            r[m] = {"acc": float(np.mean(acc)), "acc_std": float(np.std(acc, ddof=1)),
                    "em": float(np.mean(em)), "em_std": float(np.std(em, ddof=1)), "dup": float(np.mean(dup))}
        res["A_tooth_em_dup"][s] = r
        P, G = r["proposed"], r["ghorbani"]
        ratio = (1 - G["acc"]) / (1 - P["acc"]) if P["acc"] < 1 else float("inf")
        print(f"{s:28s} {len(keys):5d} | {P['acc']*100:7.2f} {G['acc']*100:7.2f} {ratio:13.2f} | "
              f"{P['em']*100:6.2f} {G['em']*100:6.2f} | {P['dup']*100:6.2f} {G['dup']*100:6.2f}")

    # B
    res["B_recognition"] = {}
    print(f"\nMissing-tooth recognition (pooled per fold, mean over folds): precision / recall / F1")
    for s in ("missing", "symmetric", "asymmetric", "unilateral", "incisor", "median_split_wrong_missing"):
        keys = S[s]
        r = {}
        for m in pa:
            vals = [recog(p, keys) for p in pa[m]]
            r[m] = {x: float(np.mean([v[x] for v in vals])) for x in ("precision", "recall", "f1")}
        res["B_recognition"][s] = r
        print(f"  {s:28s} n={len(keys):5d}  P {r['proposed']['precision']:.4f}/{r['proposed']['recall']:.4f}/{r['proposed']['f1']:.4f}"
              f"   G {r['ghorbani']['precision']:.4f}/{r['ghorbani']['recall']:.4f}/{r['ghorbani']['f1']:.4f}")

    # D: share of Ghorbani's arch-level failures that fall on median-split-wrong arches
    res["D_mechanism"] = {}
    for m in pa:
        share, wrong_fail = [], []
        for p in pa[m]:
            fails = {k for k in allk if not all(t == q for t, q, *_ in p[k])}
            share.append(len(fails & S["median_split_wrong"]) / max(1, len(fails)))
        res["D_mechanism"][m] = {"share_of_failed_arches_on_median_split_wrong": float(np.mean(share))}
    print(f"\nmedian-split-wrong arches: {len(S['median_split_wrong'])} of {len(allk)} "
          f"({len(S['median_split_wrong_missing'])} with missing teeth, {len(S['median_split_wrong_complete'])} complete)")
    for m in pa:
        print(f"  {m}: share of its failed arches that are median-split-wrong = "
              f"{res['D_mechanism'][m]['share_of_failed_arches_on_median_split_wrong']*100:.1f}%")

    # A3: error quality (pooled over folds: each fold's stats, then mean)
    res["A3_error_quality"] = {}
    print("\nA3 error quality (mean over folds)")
    for s in ("full_test", "missing", "malocclusion_II_III", "asymmetric"):
        res["A3_error_quality"][s] = {}
        for m in pa:
            qs = [error_quality(p, S[s]) for p in pa[m]]
            agg = {x: float(np.mean([q[x] for q in qs])) for x in
                   ("n_failed_arches", "mean_wrong_per_failed_arch", "share_failed_with_1_wrong", "share_failed_with_ge3_wrong")}
            tkeys = sorted({t for q in qs for t in q["error_types"]})
            agg["error_types"] = {t: float(np.mean([q["error_types"].get(t, 0.0) for q in qs])) for t in tkeys}
            res["A3_error_quality"][s][m] = agg
            print(f"  {s:20s} {m:9s} failed arches {agg['n_failed_arches']:7.1f} | wrong/failed {agg['mean_wrong_per_failed_arch']:.2f} "
                  f"| 1-wrong {agg['share_failed_with_1_wrong']*100:5.1f}% | >=3-wrong {agg['share_failed_with_ge3_wrong']*100:5.1f}% | "
                  + " ".join(f"{t} {v*100:.1f}%" for t, v in agg["error_types"].items()))

    # A4: confidence-based review
    res["A4_review"] = {}
    print("\nA4 review lowest-confidence arches: caught share of failed arches / EM of the rest (mean over folds)")
    for s in ("full_test", "missing", "malocclusion_II_III"):
        res["A4_review"][s] = {}
        for m in pa:
            curves = [review_curve(p, S[s]) for p in pa[m]]
            agg = {f: {x: float(np.mean([c[f][x] for c in curves])) for x in ("caught_share", "em_unreviewed")} for f in curves[0]}
            res["A4_review"][s][m] = {str(f): v for f, v in agg.items()}
            print(f"  {s:20s} {m:9s} " + " | ".join(f"{int(f*100)}%: {v['caught_share']*100:5.1f}% / {v['em_unreviewed']*100:5.2f}%" for f, v in agg.items()))

    # A5: model size (numbering stage) and training wall time
    res["A5_cost"] = cost_summary()
    print("\nA5 cost:", json.dumps(res["A5_cost"], indent=1))

    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT}")


def count_params(state):
    import torch
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state and not isinstance(state["model"], torch.Tensor):
        m = state["model"]
        return int(sum(p.numel() for p in m.parameters())) if hasattr(m, "parameters") else None
    return int(sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor)))


def chain_durations(chain_log):
    """Wall time (h) of each fold attempt that exited with code 0 on its first attempt."""
    import re
    from datetime import datetime
    starts, out = {}, {}
    for line in Path(chain_log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\[(.+?)\] Fold (\d+) attempt (\d+) (starting|exited \(code (\d+)\))", line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        fold, att = int(m.group(2)), int(m.group(3))
        if m.group(4) == "starting":
            starts[(fold, att)] = t
        elif m.group(5) == "0" and att == 1 and (fold, att) in starts:
            out[fold] = (t - starts[(fold, att)]).total_seconds() / 3600
    return out


def cost_summary():
    import torch
    root = TOOTH_DIR.parent
    out = {}
    try:
        from train_mirrored import ToothPositionClassifierNoTheta
        m = ToothPositionClassifierNoTheta(num_classes=12, pretrained=False)
        out["proposed_numbering_params"] = int(sum(p.numel() for p in m.parameters()))
    except Exception as e:  # noqa: BLE001
        out["proposed_numbering_params"] = f"error: {e}"
    for name, path in {"ghorbani_classifier_params": root / "comparison/ghorbani/model_cv/fold0/classify_best.pth",
                       "ghorbani_detector_params": root / "comparison/ghorbani/runs_cv/detect_pool/weights/best.pt",
                       "yoon_cascade_rcnn_params": root / "comparison/yoon/runs_cv/fold0/best_coco_bbox_mAP_50_epoch_20.pth"}.items():
        try:
            out[name] = count_params(torch.load(path, map_location="cpu", weights_only=False))
        except Exception as e:  # noqa: BLE001
            out[name] = f"error: {e}"
    for name, log in {"proposed": root / "ResNet/runs_cv/chain.log",
                      "ghorbani_classifier": root / "comparison/ghorbani/runs_cv/chain.log",
                      "yoon": root / "comparison/yoon/runs_cv/chain.log"}.items():
        d = chain_durations(log)
        out[f"{name}_train_hours_per_fold"] = {"folds": {str(k): round(v, 2) for k, v in d.items()},
                                               "median": round(float(np.median(list(d.values()))), 2) if d else None}
    return out


if __name__ == "__main__":
    main()
