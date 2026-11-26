"""
Alternative arch-level decoders for the proposed numbering module (no retraining; user idea 2026-11-26:
"weight the neighbouring-number probabilities in the Hungarian step"), GT crops + GT jaw.

  D0 hungarian   capacity-1 Hungarian on -log p (current)
  D1 neighbour   Hungarian on -log q, q = (1 - lam) p + lam * mean of the neighbouring classes' p
                 (same side digit +-1; digit 1 also neighbours digit 1 of the other side)
  D2 ordered     teeth sorted along the arch (angle around the bottom-centre of the tooth centres, in the
                 normalized Y-flipped frame where incisors are on top) must receive strictly increasing
                 positions in the anatomical left-to-right slot order (side A 8..1 | side B 1..8), solved
                 exactly by dynamic programming; implies duplicate-free numbering like Hungarian
  D3 ordered+nb  D2 on q (lam as D1)

SELECTION ON VALIDATION ONLY: validation-patient probabilities are computed on CPU from the fold models
(cached as results/valprobs_proposed_fold{k}.npy); lam and the decoder are chosen by mean validation
per-tooth accuracy; the test folds are reported for the chosen setting and for all decoders.
Output: iop/results/decoder_variants.json
Usage:  .venv/Scripts/python.exe iop/decoder_variants_iop.py
"""
import json
import os
from collections import defaultdict

import numpy as np

from e2e_common import RES, IOP_DIR
from evaluate_iop_kfold import hungarian

LAMS = (0.05, 0.1, 0.2, 0.3, 0.5)
# left-to-right slot order in the normalized frame (verified from features_iop.csv mean centres:
# upper side 0 = q1 on the left, lower side 1 = q4 on the left)
SLOT_ORDER = {"upper": [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15],
              "lower": [15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7]}


def neighbour_matrix(lam):
    A = np.eye(16) * (1 - lam)
    for c in range(16):
        side, d = divmod(c, 8)
        nb = [side * 8 + d - 1] if d > 0 else [(1 - side) * 8]  # digit 1 -> other side's digit 1
        if d < 7:
            nb.append(side * 8 + d + 1)
        for n in nb:
            A[n, c] += lam / len(nb)  # q[:, c] = (1-lam) p[:, c] + lam * mean(p[:, nb])
    return A


def ordered(p, meta, jaw):
    n = len(p)
    if n > 16:
        return hungarian(p)
    cx = (meta[:, 0] + meta[:, 2]) / 2; cy = (meta[:, 1] + meta[:, 3]) / 2
    theta = np.arctan2(cy.max() + 0.05 - cy, cx - cx.mean())  # left ~ pi, right ~ 0
    order = np.argsort(-theta, kind="stable")
    L = np.log(np.clip(p[order][:, SLOT_ORDER[jaw]], 1e-8, 1))  # (n, 16) in slot order
    dp = np.full((n, 16), -np.inf); bp = np.zeros((n, 16), int)
    dp[0] = L[0]
    for i in range(1, n):
        best = np.maximum.accumulate(np.r_[-np.inf, dp[i - 1][:-1]])  # best over slots < j
        arg = np.zeros(16, int); cur, ca = -np.inf, 0
        for j in range(16):
            if j > 0 and dp[i - 1][j - 1] > cur:
                cur, ca = dp[i - 1][j - 1], j - 1
            arg[j] = ca
        dp[i] = best + L[i]; bp[i] = arg
    j = int(np.argmax(dp[-1])); slots = [j]
    for i in range(n - 1, 0, -1):
        j = bp[i, j]; slots.append(j)
    slots = slots[::-1]
    out = np.zeros(n, int)
    out[order] = np.array(SLOT_ORDER[jaw])[slots]
    return out


def val_probs(k, rows):
    path = RES / f"valprobs_proposed_fold{k}.npy"
    if path.exists():
        return np.load(path), json.loads((RES / f"valrows_proposed_fold{k}.json").read_text())
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    from torch.utils.data import DataLoader
    import train_iop_kfold as T
    _, val, _ = T.split_fold(rows, k)
    m = T.build("proposed"); m.load_state_dict(torch.load(T.MODEL_ROOT / "proposed" / f"fold{k}" / "best.pth", map_location="cpu")); m.eval()
    with torch.no_grad():
        P = np.concatenate([m(x, mm).numpy() for x, mm, _ in DataLoader(T.IOPTeeth(val, T.eval_tf), batch_size=64)])
    ids = [r["row_id"] for r in val]
    np.save(path, P); (RES / f"valrows_proposed_fold{k}.json").write_text(json.dumps(ids))
    return P, ids


def score(P, ids, rows, dec, lam):
    A = neighbour_matrix(lam) if lam else None
    arch = defaultdict(list)
    for i, rid in enumerate(ids):
        arch[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
    ok = tot = em = 0
    for (_, jaw), idx in arch.items():
        p = P[idx]; q = p @ A if A is not None else p
        meta = np.array([[float(rows[ids[i]][c]) for c in ("x1", "y1", "x2", "y2")] for i in idx])
        cls = hungarian(q) if dec == "hungarian" else ordered(q, meta, jaw)
        y = np.array([int(rows[ids[i]]["class16"]) for i in idx])
        ok += (cls == y).sum(); tot += len(y); em += (cls == y).all()
    return ok / tot, em / len(arch)


def main():
    import train_iop_kfold as T
    rows = T.load_rows()
    settings = [("hungarian", 0)] + [("hungarian", l) for l in LAMS] + [("ordered", 0)] + [("ordered", l) for l in LAMS]
    res = {f"{d}_lam{l}": {"val_acc": [], "val_em": [], "test_acc": [], "test_em": []} for d, l in settings}
    for k in range(5):
        Pv, iv = val_probs(k, rows)
        Pt = np.load(RES / f"probs_proposed_fold{k}.npy"); it = json.loads((RES / f"rows_proposed_fold{k}.json").read_text())
        for d, l in settings:
            r = res[f"{d}_lam{l}"]
            a, e = score(Pv, iv, rows, d, l); r["val_acc"].append(a); r["val_em"].append(e)
            a, e = score(Pt, it, rows, d, l); r["test_acc"].append(a); r["test_em"].append(e)
        print(f"fold {k} done", flush=True)
    summ = {s: {m: float(np.mean(v)) for m, v in r.items()} for s, r in res.items()}
    chosen = max(summ, key=lambda s: summ[s]["val_acc"])
    print(f"{'setting':22s} {'val acc':>8s} {'val EM':>8s} | {'test acc':>8s} {'test EM':>8s}")
    for s, v in summ.items():
        print(f"{s:22s} {v['val_acc'] * 100:8.2f} {v['val_em'] * 100:8.2f} | {v['test_acc'] * 100:8.2f} {v['test_em'] * 100:8.2f}"
              + ("   <- chosen on validation" if s == chosen else ""))
    (RES / "decoder_variants.json").write_text(json.dumps({"per_fold": res, "summary": summ, "chosen_on_val": chosen}, indent=1))


if __name__ == "__main__":
    main()
