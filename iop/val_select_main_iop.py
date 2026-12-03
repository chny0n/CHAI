"""
A-2 main-model selection on the VALIDATION patients only (2026-11-30, user decision).
Candidates: numbering backbone in {archctx, archaug, archgap} x decoder in {ordered (w=0), ordered + pair-gap
term (w chosen on validation per backbone, gap_decoder_iop.py)}; the per-tooth model 'proposed' is shown as a
reference. GT crops + GT jaw, as in val_compare_archctx_iop.py / gap_decoder_iop.py. CPU only.
Validation probabilities are cached as results/valprobs_{variant}_fold{k}.npy (archaug computed here, in a
separate process because importing train_iop_archaug / train_iop_archgap patches train_iop_archctx).
Test numbers are computed for the record and written to the JSON only; the printed table is validation only.

Usage: .venv/Scripts/python.exe -u iop/val_select_main_iop.py --make archaug   (once, CPU)
       .venv/Scripts/python.exe -u iop/val_select_main_iop.py
Output: iop/results/val_select_main.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))

VARIANTS = ("proposed", "archctx", "archaug", "archgap")


def make(variant):
    import train_iop_kfold as T
    if variant == "archaug":
        import train_iop_archaug  # noqa: F401  (A.ArchModel -> context always on)
    elif variant == "archgap":
        import train_iop_archgap  # noqa: F401
    from val_compare_archctx_iop import arch_val_probs
    rows = T.load_rows()
    for k in range(5):
        P, ids = arch_val_probs(variant, k, rows)
        print(f"{variant} fold {k}: val probs {P.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", choices=["archaug", "archgap", "archctx"])
    args = ap.parse_args()
    if args.make:
        return make(args.make)
    import train_iop_kfold as T
    from e2e_common import RES
    from gap_decoder_iop import WS, train_gap_model, evaluate
    rows = T.load_rows()
    per = {v: {s: {w: [] for w in WS} for s in ("val", "test")} for v in VARIANTS}
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k)
        gm, _ = train_gap_model(tr)
        for v in VARIANTS:
            Pv = np.load(RES / f"valprobs_{v}_fold{k}.npy"); iv = json.loads((RES / f"valrows_{v}_fold{k}.json").read_text())
            Pt = np.load(RES / f"probs_{v}_fold{k}.npy"); it = json.loads((RES / f"rows_{v}_fold{k}.json").read_text())
            for s, (P, ids) in (("val", (Pv, iv)), ("test", (Pt, it))):
                r, _ = evaluate(P, ids, rows, gm, WS)
                for w in WS:
                    per[v][s][w].append(r[w])
        print(f"fold {k} done", flush=True)

    def summ(v, s, w):
        x = per[v][s][w]
        return {m: (float(np.mean([y[m] for y in x])), float(np.std([y[m] for y in x], ddof=1))) for m in ("acc", "em", "em_missing")}

    out = {}
    print(f"\nVALIDATION patients (GT crops), mean±sd over 5 folds; w* = gap weight maximizing val per-tooth acc")
    print(f"{'backbone':9s} {'decoder':10s} {'acc':>13s} {'EM':>13s} {'EM missing':>13s}")
    for v in VARIANTS:
        wstar = max(WS, key=lambda w: summ(v, "val", w)["acc"][0])
        out[v] = {"w_star": wstar, "val": {str(w): summ(v, "val", w) for w in WS}, "test": {str(w): summ(v, "test", w) for w in WS}}
        for lab, w in (("ordered", 0), (f"gap w={wstar}", wstar)):
            m = summ(v, "val", w)
            print(f"{v:9s} {lab:10s} " + " ".join(f"{m[x][0] * 100:6.2f}±{m[x][1] * 100:4.2f}" for x in ("acc", "em", "em_missing")))
    (RES / "val_select_main.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwritten", RES / "val_select_main.json", "(test numbers stored in JSON only)")


if __name__ == "__main__":
    main()
