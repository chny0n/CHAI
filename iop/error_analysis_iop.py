"""
Error analysis of the proposed numbering module on IOP-Compass (GT tooth crops + GT jaw, all 5 test
folds, Hungarian decoding unless stated). CPU only, from iop/results/probs_proposed_fold{k}.npy.

Reports
  - error types: same side digit off by 1 / off by >=2, side swap (same digit, other side),
    side swap + digit change
  - most frequent (true FDI digit/side -> predicted) confusions
  - per-digit error rate
  - "shift into a gap": wrong label equals a truly missing position of the arch
  - chain shifts: >=2 wrong teeth on one side all shifted in the same direction
  - confidence of errors (assigned-class probability), share of errors with p > 0.9
  - Hungarian effect per tooth: fixed (raw wrong -> correct) vs broken (raw correct -> wrong)
  - error rate on bilateral single-premolar-missing arches (typical orthodontic extraction pattern)
Output: iop/results/error_analysis_proposed.json
Usage:  .venv/Scripts/python.exe iop/error_analysis_iop.py
"""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from e2e_common import RES, IOP_DIR, QUADS
from evaluate_iop_kfold import hungarian, decode


def main():
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    types, conf_pairs, per_digit, err_conf = Counter(), Counter(), defaultdict(lambda: [0, 0]), []
    gap, chains, arches_failed, hung = Counter(), Counter(), 0, Counter()
    extr = [0, 0, 0, 0]  # teeth wrong, teeth, arches EM fail, arches
    for k in range(5):
        P = np.load(RES / f"probs_proposed_fold{k}.npy")
        ids = json.loads((RES / f"rows_proposed_fold{k}.json").read_text(encoding="utf-8"))
        arch = defaultdict(list)
        for i, rid in enumerate(ids):
            arch[(rows[rid]["patient_id"], rows[rid]["jaw"])].append((i, int(rows[rid]["fdi_number"])))
        for (pid, jaw), items in arch.items():
            idx = [i for i, _ in items]; truth = [t for _, t in items]
            Pa = P[idx]; hc = hungarian(Pa); rc = Pa.argmax(1)
            pred = [decode(jaw, c) for c in hc]; rawp = [decode(jaw, c) for c in rc]
            present = set(truth)
            ta, tb = QUADS[jaw]
            missing = {q * 10 + d for q in (ta, tb) for d in range(1, 9) if q * 10 + d not in present}
            wrong_side = defaultdict(list)
            for j, (t, p, r) in enumerate(zip(truth, pred, rawp)):
                per_digit[t % 10][1] += 1
                hung[("raw_ok" if r == t else "raw_wrong") + "->" + ("ok" if p == t else "wrong")] += 1
                if p == t:
                    continue
                per_digit[t % 10][0] += 1
                same_side = p // 10 == t // 10
                dd = p % 10 - t % 10
                types["side_same_digit_off1" if same_side and abs(dd) == 1 else
                      "side_same_digit_off2+" if same_side else
                      "side_swap_same_digit" if dd == 0 else "side_swap_digit_changed"] += 1
                conf_pairs[(t, p)] += 1
                err_conf.append(float(Pa[j, hc[j]]))
                gap["into_missing_position" if p in missing else "into_present_position"] += 1
                if same_side:
                    wrong_side[t // 10].append(np.sign(dd))
            if any(p != t for p, t in zip(pred, truth)):
                arches_failed += 1
                if any(len(v) >= 2 and len(set(v)) == 1 for v in wrong_side.values()):
                    chains["chain_shift_arch"] += 1
            # extraction-like: the same single premolar (4 or 5) missing on both sides, nothing else in 1-6
            ma = {d for d in range(1, 7) if ta * 10 + d not in present}; mb = {d for d in range(1, 7) if tb * 10 + d not in present}
            if ma == mb and ma in ({4}, {5}):
                extr[0] += sum(p != t for p, t in zip(pred, truth)); extr[1] += len(truth)
                extr[2] += any(p != t for p, t in zip(pred, truth)); extr[3] += 1
    n_err = sum(types.values())
    out = {
        "n_errors": n_err,
        "error_types": {k: f"{v} ({v / n_err * 100:.1f}%)" for k, v in types.most_common()},
        "top_confusions": [f"{t}->{p}: {c}" for (t, p), c in conf_pairs.most_common(20)],
        "per_digit_error_rate": {d: f"{w / n * 100:.2f}% ({w}/{n})" for d, (w, n) in sorted(per_digit.items())},
        "wrong_label_target": {k: f"{v} ({v / n_err * 100:.1f}%)" for k, v in gap.items()},
        "failed_arches": arches_failed,
        "chain_shift_arches": f"{chains['chain_shift_arch']} ({chains['chain_shift_arch'] / max(arches_failed, 1) * 100:.1f}% of failed)",
        "error_confidence": {"median": float(np.median(err_conf)), "share_p_gt_0.9": float(np.mean(np.array(err_conf) > 0.9))},
        "hungarian_per_tooth": dict(hung),
        "extraction_like_arches": {"n": extr[3], "tooth_error_rate": extr[0] / max(extr[1], 1), "em": 1 - extr[2] / max(extr[3], 1)},
    }
    (RES / "error_analysis_proposed.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
