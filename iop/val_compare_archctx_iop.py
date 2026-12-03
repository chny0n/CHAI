"""
Validation-only model selection among proposed / relpos / archctx (2026-11-28, user request after the
end-to-end test results). Same criterion for all three: validation patients of each fold, GT crops + GT
jaw, per-tooth accuracy and exact-match rate after the adopted ordered decoder (and Hungarian).
Proposed uses the cached validation probabilities (results/valprobs_proposed_fold{k}.npy); the
arch-level models are run on CPU and cached as results/valprobs_{variant}_fold{k}.npy.
Output: iop/results/val_compare_archctx.json
Usage:  .venv/Scripts/python.exe -u iop/val_compare_archctx_iop.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as A  # noqa: E402
from decoder_variants_iop import score, val_probs  # noqa: E402
from e2e_common import RES  # noqa: E402


def arch_val_probs(variant, k, rows):
    path = RES / f"valprobs_{variant}_fold{k}.npy"
    if path.exists():
        return np.load(path), json.loads((RES / f"valrows_{variant}_fold{k}.json").read_text())
    _, val, _ = T.split_fold(rows, k)
    m = A.ArchModel(context=variant == "archctx")
    m.load_state_dict(torch.load(T.MODEL_ROOT / variant / f"fold{k}" / "best.pth", map_location="cpu"))
    preds = A.predict(m, DataLoader(A.Arches(A.group(val), T.eval_tf, False), batch_size=8, collate_fn=A.collate),
                      torch.device("cpu"))
    ids = [int(i) for rid, _, _ in preds for i in rid]
    P = np.concatenate([p for _, p, _ in preds])
    np.save(path, P); (RES / f"valrows_{variant}_fold{k}.json").write_text(json.dumps(ids))
    return P, ids


def main():
    rows = T.load_rows()
    res = {v: {f"{d}_{m}": [] for d in ("ordered", "hungarian") for m in ("acc", "em")} for v in ("proposed", "relpos", "archctx")}
    for k in range(5):
        for v in res:
            P, ids = val_probs(k, rows) if v == "proposed" else arch_val_probs(v, k, rows)
            for d in ("ordered", "hungarian"):
                a, e = score(P, ids, rows, d, 0)
                res[v][f"{d}_acc"].append(float(a)); res[v][f"{d}_em"].append(float(e))
        print(f"fold {k}: " + "  ".join(f"{v} {res[v]['ordered_acc'][-1] * 100:.2f}/{res[v]['ordered_em'][-1] * 100:.2f}"
                                       for v in res), flush=True)
    summ = {v: {m: float(np.mean(x)) for m, x in r.items()} for v, r in res.items()}
    print(f"{'model':10s} {'ord acc':>8s} {'ord EM':>8s} {'hung acc':>9s} {'hung EM':>8s}")
    for v, s in summ.items():
        print(f"{v:10s} {s['ordered_acc'] * 100:8.2f} {s['ordered_em'] * 100:8.2f} {s['hungarian_acc'] * 100:9.2f} {s['hungarian_em'] * 100:8.2f}")
    (RES / "val_compare_archctx.json").write_text(json.dumps({"per_fold": res, "summary": summ}, indent=1))


if __name__ == "__main__":
    main()
