"""
GT-crop (numbering-only) results of the proposed model in the common record format of
iop/e2e_common.py, so iop/analyze_e2e_iop.py can analyse them too (internal analyses such as
Hungarian on/off; possible Table III). "Detections" = the GT boxes themselves, jaw = GT jaw.

Decoders: order-constrained assignment (main, "gtcrop_{v}"), Hungarian ("_hung"), argmax ("_raw").
Output: iop/results/e2e_gtcrop_{variant}[_hung|_raw]_fold{k}.json
Usage:  .venv/Scripts/python.exe iop/gtcrop_records_iop.py
"""
import csv
import json
from collections import defaultdict

import numpy as np

from e2e_common import RES, IOP_DIR, gt_index, record, save
from evaluate_iop_kfold import hungarian, decode
from decoder_variants_iop import ordered


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="proposed")
    v_name = ap.parse_args().variant
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    for k in range(5):
        pp = RES / f"probs_{v_name}_fold{k}.npy"
        if not pp.exists():
            continue
        P = np.load(pp); ids = json.loads((RES / f"rows_{v_name}_fold{k}.json").read_text(encoding="utf-8"))
        pos = {rid: i for i, rid in enumerate(ids)}
        arch = defaultdict(list)
        for rid in ids:
            arch[f"{rows[rid]['patient_id']}|{rows[rid]['jaw']}"].append(rid)
        recs, hung, raw = {}, {}, {}
        for key in arch:
            v = gt[key]; jaw = key.split("|")[1]
            fdis = [int(f) for f in v["boxes"]]; boxes = [v["boxes"][str(f)] for f in fdis]
            rids = [v["row_ids"][str(f)] for f in fdis]
            Pa = P[[pos[r] for r in rids]]
            meta = np.array([[float(rows[r][c]) for c in ("x1", "y1", "x2", "y2")] for r in rids])
            for out, cls in ((recs, ordered(Pa, meta, jaw)), (hung, hungarian(Pa)), (raw, Pa.argmax(1))):
                out[key] = record(fdis, boxes, boxes, [decode(jaw, c) for c in cls], Pa[np.arange(len(cls)), cls], jaw)
        save(f"gtcrop_{v_name}", k, recs); save(f"gtcrop_{v_name}_hung", k, hung); save(f"gtcrop_{v_name}_raw", k, raw)
        print(f"[gtcrop {v_name} fold{k}] {len(recs)} arches")


if __name__ == "__main__":
    main()
