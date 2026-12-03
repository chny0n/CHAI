"""
archgap (exploratory, 2026-11-29; user idea after the gap-aware decoder): archctx with explicit local
spacing features in the meta branch, so the classifier itself can see that a neighbour is unusually far
away (an empty position) instead of leaving that to the decoder only.

Gap features (n, 6), teeth sorted along the arch with the same angular sort as the ordered decoder
(decoder_variants_iop.ordered / gap_decoder_iop.sort_arch), normalized frame, lower jaw Y-flipped:
  distance to the previous / next tooth along the arch / arch median tooth size,
  the same distances / mean size of the two teeth of the pair,
  is-first / is-last tooth along the arch (distance features are 0 there).
Only raw geometry is used (no gap-model probabilities: the gap model is fit on the same training
patients, so its training-set outputs would leak). The features are computed AFTER tooth dropout, so
training arches also show artificial gaps.

Everything else is archctx (train_iop_archctx.py): ResNet18 + meta MLP (now 4 + 6 + 6 inputs),
2-layer Transformer over the arch, label smoothing 0.1, tooth dropout, Adam 1e-4, early stopping on
validation accuracy after Hungarian. Selection against archctx on the VALIDATION patients only.
Outputs: iop/model_kfold/archgap/fold{k}/, results/probs_archgap_fold{k}.npy, e2e_archgap_* (+ _hung, _raw)
Usage:   .venv/Scripts/python.exe -u iop/train_iop_archgap.py [--folds 0 1 2 3 4] [--smoke]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as A  # noqa: E402

N_GAP = 6
VARIANT = "archgap"
_rel_features = A.rel_features


def gap_features(meta):
    m = np.asarray(meta, float)[:, :4]; n = len(m)
    cx, cy = (m[:, 0] + m[:, 2]) / 2, (m[:, 1] + m[:, 3]) / 2
    size = np.sqrt(np.clip((m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1]), 1e-8, None)); med = np.median(size)
    theta = np.arctan2(cy.max() + 0.05 - cy, cx - cx.mean())
    order = np.argsort(-theta, kind="stable")
    out = np.zeros((n, N_GAP), np.float32)
    for r, i in enumerate(order):
        for side, nb_r in ((0, r - 1), (1, r + 1)):
            if 0 <= nb_r < n:
                j = order[nb_r]; d = np.hypot(cx[j] - cx[i], cy[j] - cy[i])
                out[i, side] = d / med; out[i, 2 + side] = d / ((size[i] + size[j]) / 2)
            else:
                out[i, 4 + side] = 1.0
    return out


def rel_plus_gap(meta):
    return np.concatenate([_rel_features(meta), gap_features(meta)], 1).astype(np.float32)


class ArchGapModel(A.ArchModel):
    """archctx architecture with the larger meta input; always uses the arch context."""
    def __init__(self, context=True, n_meta=4 + A.N_REL + N_GAP, d=256):
        super().__init__(True, n_meta, d)


# train_iop_archctx looks these up at call time, so its run / e2e / predict use the archgap inputs
A.rel_features = rel_plus_gap
A.ArchModel = ArchGapModel


def smoke():
    rows = T.load_rows()
    keep = set(sorted({r["patient_id"] for r in rows})[:60])
    rows = [r for r in rows if r["patient_id"] in keep]
    arches = A.group(rows)
    # 1) feature sanity: spacing next to a truly missing position vs between adjacent teeth
    from decoder_variants_iop import SLOT_ORDER
    d_adj, d_gap = [], []
    for rs in arches:
        jaw = rs[0]["jaw"]; meta = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs])
        g = gap_features(meta); slot = np.array([SLOT_ORDER[jaw].index(int(r["class16"])) for r in rs])
        o = np.argsort(-np.arctan2(((meta[:, 1] + meta[:, 3]) / 2).max() + 0.05 - (meta[:, 1] + meta[:, 3]) / 2,
                                   (meta[:, 0] + meta[:, 2]) / 2 - ((meta[:, 0] + meta[:, 2]) / 2).mean()), kind="stable")
        for a, b in zip(o[:-1], o[1:]):
            (d_gap if slot[b] - slot[a] > 1 else d_adj).append(g[a, 1])
    print(f"feature check: d_next/median size  adjacent {np.mean(d_adj):.2f} (n={len(d_adj)})  "
          f"across an empty position {np.mean(d_gap):.2f} (n={len(d_gap)})")
    # 2) forward / backward and a few optimizer steps on CPU
    m = ArchGapModel(); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    dl = DataLoader(A.Arches(arches[:16], T.train_tf, True), batch_size=4, shuffle=True, collate_fn=A.collate)
    for step, (img, meta, y, mask, _) in enumerate(dl):
        assert meta.shape[-1] == 4 + A.N_REL + N_GAP, meta.shape
        opt.zero_grad(); loss = F.cross_entropy(m(img, meta, mask)[mask], y[mask], label_smoothing=0.1)
        loss.backward(); opt.step()
        print(f"step {step}: meta dim {meta.shape[-1]}, loss {loss.item():.3f}")
    # 3) inference path used by validation / test / e2e
    preds = A.predict(m, DataLoader(A.Arches(arches[:4], T.eval_tf, False), batch_size=2, collate_fn=A.collate), torch.device("cpu"))
    print(f"predict: {len(preds)} arches, probs shape {preds[0][1].shape}, rows sum {preds[0][1].sum(1)[:3].round(3)}")
    print(f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M -- smoke OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="tiny CPU check of features, training step and inference")
    args = ap.parse_args()
    if args.smoke:
        smoke(); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = T.load_rows()
    for k in args.folds:
        A.run(VARIANT, k, rows, device)
        A.e2e(VARIANT, k, device)


if __name__ == "__main__":
    main()
