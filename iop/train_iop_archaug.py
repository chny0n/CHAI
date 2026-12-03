"""
archaug (2026-11-30, exploratory): archctx retrained with POSITION-BALANCED missing-tooth augmentation.

Motivation: on the AIHub external test with GT crops, archctx loses to the per-tooth proposed model on arches
with missing teeth (EM 26.86 vs 37.83). Almost half of AIHub's missing arches lack both SECOND premolars
(5,5), where archctx reaches EM 7.5 vs 27.3 and mostly calls the remaining premolar a 5 (true 4 -> 5),
whereas in IOP-Compass the most common pattern is the orthodontic FIRST-premolar extraction (4,4). The
arch-context module seems to have learned the training-set missing-tooth prior.

Augmentation (replaces archctx's uniform 1-2 tooth dropout): with probability P_AUG a training arch loses
the teeth of one position digit d in 1..8, in one quadrant or in both (50/50). d is drawn with weight
max(T - m_d, T / 8), where m_d is the number of training quadrants that naturally lack digit d and
T = max(m_1..m_7), so that after augmentation the positions 1..7 are missing at a similar rate; 8 (third
molars, naturally absent in most arches) and the already common digits keep the floor weight T / 8. Crops and
coordinates of the removed teeth are dropped; the space they leave stays in the remaining coordinates.
Architecture, losses, early stopping (validation patients, Hungarian accuracy), folds: identical to archctx.

Outputs: iop/model_kfold/archaug/fold{k}/best.pth, probs_archaug_fold{k}.npy, rows_archaug_fold{k}.json,
         e2e_archaug[_hung|_raw]_fold{k}.json
Usage:   .venv/Scripts/python.exe -u iop/train_iop_archaug.py [--smoke]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as A  # noqa: E402

VARIANT = "archaug"
P_AUG = 0.5
_Orig = A.ArchModel


class ArchAugModel(_Orig):
    """archctx architecture whatever the variant name (A.run / A.e2e pass context=variant == 'archctx')"""
    def __init__(self, context=True, **kw):
        super().__init__(True, **kw)


def digit_weights(arches):
    m = Counter()
    for rs in arches:
        fd = {int(r["fdi_number"]) for r in rs}
        for q in {f // 10 for f in fd}:
            for d in range(1, 9):
                m[d] += q * 10 + d not in fd
    T7 = max(m[d] for d in range(1, 8))
    w = np.array([max(T7 - m[d], T7 / 8) for d in range(1, 9)], float)
    return w / w.sum(), dict(m)


def augment(rs, weights):
    if np.random.rand() >= P_AUG:
        return rs
    fd = [int(r["fdi_number"]) for r in rs]
    d = int(np.random.choice(np.arange(1, 9), p=weights))
    qs = sorted({f // 10 for f in fd if f % 10 == d})
    if not qs:
        return rs
    if len(qs) == 2 and np.random.rand() < 0.5:
        qs = [qs[np.random.randint(2)]]
    drop = {q * 10 + d for q in qs}
    kept = [r for r, f in zip(rs, fd) if f not in drop]
    return kept if len(kept) >= 2 else rs


class BalancedArches(A.Arches):
    weights = None  # set from the training arches in run()

    def __getitem__(self, i):
        rs = augment(self.arches[i], self.weights) if self.drop else self.arches[i]
        meta = np.array([[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in rs], np.float32)
        meta = np.concatenate([meta, A.rel_features(meta)], 1)
        img = torch.stack([self.tf(Image.open(T.CROP_DIR / r["crop"]).convert("RGB")) for r in rs])
        return img, torch.from_numpy(meta), torch.tensor([int(r["class16"]) for r in rs]), [r["row_id"] for r in rs]


A.ArchModel = ArchAugModel
A.Arches = BalancedArches
_orig_run = A.run


def run(variant, k, rows, device, **kw):
    tr, _, _ = T.split_fold(rows, k)
    BalancedArches.weights, m = digit_weights(A.group(tr))
    print(f"[archaug fold{k}] natural missing quadrants per digit {m}; draw weights "
          f"{dict(zip(range(1, 9), BalancedArches.weights.round(3)))}", flush=True)
    _orig_run(variant, k, rows, device, **kw)


def smoke():
    rows = T.load_rows()
    arches = A.group(rows)
    BalancedArches.weights, m = digit_weights(arches)
    print("natural", m, "weights", BalancedArches.weights.round(3))
    np.random.seed(0)
    eff, removed = Counter(), Counter()
    for i in range(20000):
        rs = arches[i % len(arches)]; kept = augment(rs, BalancedArches.weights)
        removed[len(rs) - len(kept)] += 1
        fd_all = {int(r["fdi_number"]) for r in rs}; fk = {int(r["fdi_number"]) for r in kept}
        for q in {f // 10 for f in fd_all}:
            for d in range(1, 9):
                eff[d] += q * 10 + d not in fk
    print("teeth removed per sample:", dict(sorted(removed.items())))
    print("effective missing quadrants per digit, 20000 samples (natural x 20000/n_arches in brackets):",
          {d: (eff[d], round(m[d] * 20000 / len(arches))) for d in range(1, 9)})
    _, y = BalancedArches(arches[:2], T.eval_tf, True)[0][1:3]
    print("item ok", tuple(y.shape))
    mm = ArchAugModel(context=False)
    assert mm.context, "context must be on"
    print("smoke OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke(); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = T.load_rows()
    for k in args.folds:
        run(VARIANT, k, rows, device)
        A.e2e(VARIANT, k, device)


if __name__ == "__main__":
    main()
