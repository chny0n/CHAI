"""
GT-crop (numbering-only) records for the final main model (2026-12-01, decision A-2): sibling of
gtcrop_records_iop.py (not edited). "Detections" = the GT boxes, jaw = GT jaw, common record format of
iop/e2e_common.py so iop/analyze_e2e_iop.py can analyse them.

For every numbering backbone given, the probabilities of results/probs_{variant}_fold{k}.npy are decoded by
  gtcrop_{variant}_gap     ordered assignment + pair-gap term (gap_decoder_iop.gap_ordered, w = W_MAIN),
                           pair model fit on the fold's TRAINING patients
and, for backbones without gtcrop_records_iop.py output yet (e.g. archgap), also
  gtcrop_{variant}         ordered assignment
  gtcrop_{variant}_hung    Hungarian assignment
  gtcrop_{variant}_raw     independent argmax
The main model is gtcrop_archgap_gap. CPU only.
Usage:  .venv/Scripts/python.exe -u iop/gtcrop_records_main_iop.py [--variants archgap proposed relpos archctx]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
from e2e_common import RES, gt_index, record, save  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from gap_decoder_iop import pair_features, gap_ordered, train_gap_model  # noqa: E402
import train_iop_kfold as T  # noqa: E402

W_MAIN = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["archgap", "proposed", "relpos", "archctx"])
    args = ap.parse_args()
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    trows = T.load_rows()
    for k in range(5):
        tr, _, _ = T.split_fold(trows, k)
        gm = train_gap_model(tr)[0]
        for v in args.variants:
            P = np.load(RES / f"probs_{v}_fold{k}.npy")
            ids = json.loads((RES / f"rows_{v}_fold{k}.json").read_text(encoding="utf-8"))
            pos = {rid: i for i, rid in enumerate(ids)}
            arch = defaultdict(list)
            for rid in ids:
                arch[f"{rows[rid]['patient_id']}|{rows[rid]['jaw']}"].append(rid)
            full = not (RES / f"e2e_gtcrop_{v}_fold{k}.json").exists()
            out = {s: {} for s in (("_gap", "", "_hung", "_raw") if full else ("_gap",))}
            for key in arch:
                g = gt[key]; jaw = key.split("|")[1]
                fdis = [int(x) for x in g["boxes"]]; boxes = [g["boxes"][str(x)] for x in fdis]
                rids = [g["row_ids"][str(x)] for x in fdis]
                Pa = P[[pos[r] for r in rids]]
                meta = np.array([[float(rows[r][c]) for c in ("x1", "y1", "x2", "y2")] for r in rids])
                if len(rids) >= 2:
                    _, Fp = pair_features(meta, jaw)
                    gl = np.log(np.clip(gm.predict_proba(Fp), 1e-6, 1))
                    cls_gap = gap_ordered(Pa, meta, jaw, gl, W_MAIN)
                else:
                    cls_gap = Pa.argmax(1)
                dec = {"_gap": cls_gap}
                if full:
                    dec.update({"": ordered(Pa, meta, jaw), "_hung": hungarian(Pa), "_raw": Pa.argmax(1)})
                for s, cls in dec.items():
                    out[s][key] = record(fdis, boxes, boxes, [decode(jaw, c) for c in cls], Pa[np.arange(len(cls)), cls], jaw)
            for s, o in out.items():
                save(f"gtcrop_{v}{s}", k, o)
            em = np.mean([r["gt"] == r["pred"] for r in out["_gap"].values()])
            print(f"[gtcrop {v} fold{k}] {len(arch)} arches, written {list(out)}; gap-term EM {em * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
