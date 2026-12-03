"""
GT-crop records with the pair-gap term at each numbering model's OWN validation-selected weight
(2026-12-02, main model revised to relpos, user decision "B"). Sibling of gtcrop_records_main_iop.py (which uses
w = 1.0 for every model and is left unchanged). w* per model from results/val_select_main.json and
results/val_select_relpos.json (validation per-tooth accuracy after assignment, gap_decoder_iop.WS).

Writes  gtcrop_{variant}_gapw   ordered assignment + pair-gap term with w = w*(variant)
The main model is gtcrop_relpos_gapw (w* = 0.5). CPU only.
Usage:  .venv/Scripts/python.exe -u iop/gtcrop_records_valw_iop.py [--variants relpos proposed archctx archgap]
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
from evaluate_iop_kfold import decode  # noqa: E402
from gap_decoder_iop import pair_features, gap_ordered, train_gap_model  # noqa: E402
import train_iop_kfold as T  # noqa: E402


def w_star():
    ws = {k: v["w_star"] for k, v in json.loads((RES / "val_select_main.json").read_text()).items()}
    ws.update({k: v["w_star"] for k, v in json.loads((RES / "val_select_relpos.json").read_text()).items()})
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["relpos", "proposed", "archctx", "archgap"])
    args = ap.parse_args()
    ws = w_star()
    print("validation-selected w:", {v: ws[v] for v in args.variants}, flush=True)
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
            out = {}
            for key in arch:
                g = gt[key]; jaw = key.split("|")[1]
                fdis = [int(x) for x in g["boxes"]]; boxes = [g["boxes"][str(x)] for x in fdis]
                rids = [g["row_ids"][str(x)] for x in fdis]
                Pa = P[[pos[r] for r in rids]]
                meta = np.array([[float(rows[r][c]) for c in ("x1", "y1", "x2", "y2")] for r in rids])
                if len(rids) >= 2:
                    _, Fp = pair_features(meta, jaw)
                    gl = np.log(np.clip(gm.predict_proba(Fp), 1e-6, 1))
                    cls = gap_ordered(Pa, meta, jaw, gl, ws[v])
                else:
                    cls = Pa.argmax(1)
                out[key] = record(fdis, boxes, boxes, [decode(jaw, c) for c in cls], Pa[np.arange(len(cls)), cls], jaw)
            save(f"gtcrop_{v}_gapw", k, out)
            em = np.mean([r["gt"] == r["pred"] for r in out.values()])
            print(f"[gtcrop {v} fold{k}] w={ws[v]} EM {em * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
