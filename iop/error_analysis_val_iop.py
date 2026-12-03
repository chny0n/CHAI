"""
Error analysis on the VALIDATION patients only (2026-12-01, revtodo "오류 분석 수치를 검증 fold만으로").
Sibling of error_analysis_iop.py (same definitions, not edited), GT crops + GT jaw, CPU only, using the
cached validation probabilities results/valprobs_{variant}_fold{k}.npy (val_select_main_iop.py).

Decoders reported:
  proposed / hung      per-tooth model, Hungarian assignment (the analysis that motivated the arch model)
  proposed / ordered   per-tooth model, anatomically ordered assignment
  archgap  / ordered   archgap backbone, ordered assignment (gap term off)
  archgap  / gap       main model: archgap + pair-gap term, w = 1.0 (pair model fit on the fold's training rows)
Per decoder: share of wrong teeth that got a neighbouring position on the same side (digit off by 1),
share of wrong labels that are positions truly missing from the arch, number of wrong teeth / teeth.
Output: iop/results/error_analysis_val.json
Usage:  .venv/Scripts/python.exe -u iop/error_analysis_val_iop.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
from e2e_common import RES, QUADS  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from gap_decoder_iop import pair_features, gap_ordered, train_gap_model, meta_of  # noqa: E402

W_MAIN = 1.0
SETS = (("proposed", "hung"), ("proposed", "ordered"), ("archgap", "ordered"), ("archgap", "gap"))


def main():
    rows = T.load_rows()
    cnt = {s: Counter() for s in SETS}
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k)
        gm = train_gap_model(tr)[0]
        for v in ("proposed", "archgap"):
            P = np.load(RES / f"valprobs_{v}_fold{k}.npy")
            ids = json.loads((RES / f"valrows_{v}_fold{k}.json").read_text(encoding="utf-8"))
            arch = defaultdict(list)
            for i, rid in enumerate(ids):
                arch[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
            for (_, jaw), idx in arch.items():
                rs = [rows[ids[i]] for i in idx]; Pa = P[idx]; meta = meta_of(rs)
                truth = [int(r["fdi_number"]) for r in rs]
                present = set(truth); ta, tb = QUADS[jaw]
                missing = {q * 10 + d for q in (ta, tb) for d in range(1, 9) if q * 10 + d not in present}
                for (vv, dec) in SETS:
                    if vv != v:
                        continue
                    if dec == "hung":
                        cls = hungarian(Pa)
                    elif dec == "ordered":
                        cls = ordered(Pa, meta, jaw)
                    elif len(rs) >= 2:
                        _, Fp = pair_features(meta, jaw)
                        cls = gap_ordered(Pa, meta, jaw, np.log(np.clip(gm.predict_proba(Fp), 1e-6, 1)), W_MAIN)
                    else:
                        cls = Pa.argmax(1)
                    c = cnt[(vv, dec)]
                    pred = [decode(jaw, x) for x in cls]
                    c["arches"] += 1; c["em_fail"] += any(p != t for p, t in zip(pred, truth))
                    for t, p in zip(truth, pred):
                        c["teeth"] += 1
                        if p == t:
                            continue
                        c["wrong"] += 1
                        c["same_side_off1"] += (p // 10 == t // 10 and abs(p % 10 - t % 10) == 1)
                        c["into_missing"] += p in missing
        print(f"fold {k} done", flush=True)
    out = {}
    for s, c in cnt.items():
        out[f"{s[0]}/{s[1]}"] = {
            "teeth": c["teeth"], "wrong": c["wrong"], "arches": c["arches"], "em_fail": c["em_fail"],
            "share_same_side_off1": c["same_side_off1"] / max(c["wrong"], 1),
            "share_into_missing": c["into_missing"] / max(c["wrong"], 1)}
    (RES / "error_analysis_val.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for s, o in out.items():
        print(f"{s:18s} wrong {o['wrong']}/{o['teeth']}  EM-fail {o['em_fail']}/{o['arches']}  "
              f"same-side +-1 {o['share_same_side_off1'] * 100:.1f}%  into missing {o['share_into_missing'] * 100:.1f}%")


if __name__ == "__main__":
    main()
