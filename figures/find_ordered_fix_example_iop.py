"""
Candidate search for the assignment figure of the IOP-Compass version (2026-11-29, main model archctx):
test-fold arches (ground-truth crops + jaw, fold models of iop/train_iop_archctx.py) where independent
argmax gives a duplicated or wrong number, Hungarian assignment is still wrong, and the anatomically
ordered assignment numbers every tooth correctly. Prints candidates, arches with missing teeth first.
Torch-free.  Usage: .venv/Scripts/python.exe figures/find_ordered_fix_example_iop.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "iop"))
from train_iop_kfold import load_rows  # noqa: E402
from evaluate_iop_kfold import hungarian  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402

RES = ROOT / "iop" / "results"


def main():
    rows = load_rows()
    cands = []
    for k in range(5):
        P = np.load(RES / f"probs_archctx_fold{k}.npy"); ids = json.loads((RES / f"rows_archctx_fold{k}.json").read_text())
        arch = defaultdict(list)
        for i, rid in enumerate(ids):
            arch[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
        for (pid, jaw), idx in arch.items():
            p = P[idx]; y = np.array([int(rows[ids[i]]["class16"]) for i in idx])
            meta = np.array([[float(rows[ids[i]][c]) for c in ("x1", "y1", "x2", "y2")] for i in idx])
            a, h, o = p.argmax(1), hungarian(p), ordered(p, meta, jaw)
            if not (o == y).all() or (h == y).all():
                continue
            dup = sum(n - 1 for n in Counter(a.tolist()).values() if n > 1)
            digits = {int(rows[ids[i]]["fdi_number"]) % 10 for i in idx}
            fdis = sorted(int(rows[ids[i]]["fdi_number"]) for i in idx)
            tens = {f // 10 for f in fdis}
            missing = sorted(q * 10 + d for q in tens for d in range(1, 7) if q * 10 + d not in fdis)
            cands.append((len(missing) == 0, -(a != y).sum(), k, pid, jaw, len(idx), int((a != y).sum()), dup,
                          int((h != y).sum()), missing))
    cands.sort()
    print("fold patient jaw n | argmax wrong, dup | hungarian wrong | missing 1-6")
    for c in cands[:25]:
        print(c[2], c[3], c[4], c[5], "|", c[6], c[7], "|", c[8], "|", c[9])
    print(len(cands), "candidates")


if __name__ == "__main__":
    main()
