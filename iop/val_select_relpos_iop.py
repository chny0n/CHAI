"""
Completes the A-2 validation selection (iop/val_select_main_iop.py) with the relpos numbering model
(per-tooth + arch-relative geometry, tooth dropout, label smoothing; iop/train_iop_archctx.py variant relpos),
which appears as a row of the numbering-model ablation table but was not among the original candidates
(2026-12-02, user decision). Same protocol: GT crops + GT jaw, VALIDATION patients, per-fold pair-gap model
fit on the training patients, w over gap_decoder_iop.WS chosen by validation per-tooth accuracy. CPU only.
Validation probabilities are cached as results/valprobs_relpos_fold{k}.npy.

Usage:  .venv/Scripts/python.exe -u iop/val_select_relpos_iop.py
Output: iop/results/val_select_relpos.json  (same layout as one entry of val_select_main.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))


def main():
    import train_iop_kfold as T
    from e2e_common import RES
    from gap_decoder_iop import WS, train_gap_model, evaluate
    from val_compare_archctx_iop import arch_val_probs  # relpos -> ArchModel(context=False), 4 + 6 meta inputs
    rows = T.load_rows()
    per = {s: {w: [] for w in WS} for s in ("val", "test")}
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k)
        gm, _ = train_gap_model(tr)
        Pv, iv = arch_val_probs("relpos", k, rows)
        Pt = np.load(RES / f"probs_relpos_fold{k}.npy"); it = json.loads((RES / f"rows_relpos_fold{k}.json").read_text())
        for s, (P, ids) in (("val", (Pv, iv)), ("test", (Pt, it))):
            r, _ = evaluate(P, ids, rows, gm, WS)
            for w in WS:
                per[s][w].append(r[w])
        print(f"fold {k} done", flush=True)

    def summ(s, w):
        x = per[s][w]
        return {m: (float(np.mean([y[m] for y in x])), float(np.std([y[m] for y in x], ddof=1))) for m in ("acc", "em", "em_missing")}

    wstar = max(WS, key=lambda w: summ("val", w)["acc"][0])
    out = {"relpos": {"w_star": wstar, "val": {str(w): summ("val", w) for w in WS}, "test": {str(w): summ("test", w) for w in WS}}}
    print("VALIDATION relpos: " + " ".join(f"w={w}:{summ('val', w)['acc'][0] * 100:.2f}" for w in WS) + f"  -> w*={wstar}")
    (RES / "val_select_relpos.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
