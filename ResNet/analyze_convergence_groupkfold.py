"""
Convergence comparison (advisor feedback 2026-11-25, todo 11-c): does adding the coordinate
(meta-vector) branch make the classifier converge faster than the image branch alone?

Reads the per-epoch histories stored in each fold's checkpoint.pth (same Adam/lr=1e-4/bs=128/
patience=10 settings for all variants) and reports, per variant and fold:
  - best epoch (epoch with the highest validation accuracy, 1-based; this is the saved best.pth)
  - total epochs run before early stopping
  - first epoch whose validation accuracy is within 0.1 / 0.5 percentage points of that fold's best
  - validation accuracy after epoch 1, 3, 5
Paired fold-wise differences (proposed - image_only) are summarized at the end.

Usage:
    .venv/Scripts/python.exe ResNet/analyze_convergence_groupkfold.py
"""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "proposed": ROOT / "model_cv",
    "image_only": ROOT / "model_cv_image_only",
    "meta_only": ROOT / "model_cv_meta_only",
}
OUT = ROOT / "results_cv" / "chai_convergence_groupkfold.json"
N_FOLDS = 10


def first_epoch_within(val_accs, best, tol):
    for i, a in enumerate(val_accs):
        if a >= best - tol:
            return i + 1
    return len(val_accs)


def fold_stats(ckpt_path):
    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    va = [float(x) for x in c["val_accs"]]
    vl = [float(x) for x in c["val_losses"]]
    best = max(va)
    return {
        "epochs_run": len(va),
        "best_epoch": int(np.argmax(va)) + 1,
        "best_val_acc": best,
        "epoch_within_0.1pp": first_epoch_within(va, best, 0.001),
        "epoch_within_0.5pp": first_epoch_within(va, best, 0.005),
        "val_acc_ep1": va[0],
        "val_acc_ep3": va[2] if len(va) > 2 else None,
        "val_acc_ep5": va[4] if len(va) > 4 else None,
        "min_val_loss_epoch": int(np.argmin(vl)) + 1,
        "val_accs": va,
        "val_losses": vl,
    }


def main():
    res = {}
    for v, d in VARIANTS.items():
        res[v] = {}
        for k in range(N_FOLDS):
            p = d / f"fold{k}" / "checkpoint.pth"
            if p.exists():
                res[v][k] = fold_stats(p)
    keys = ["epochs_run", "best_epoch", "epoch_within_0.1pp", "epoch_within_0.5pp",
            "min_val_loss_epoch", "val_acc_ep1", "val_acc_ep3", "val_acc_ep5", "best_val_acc"]
    summary = {}
    for v in res:
        summary[v] = {}
        for key in keys:
            xs = np.array([res[v][k][key] for k in res[v] if res[v][k][key] is not None], float)
            summary[v][key] = {"mean": float(xs.mean()), "std": float(xs.std(ddof=1)),
                               "min": float(xs.min()), "max": float(xs.max()), "n": int(len(xs))}
    paired = {}
    folds = sorted(set(res["proposed"]) & set(res["image_only"]))
    for key in keys:
        d = np.array([res["proposed"][k][key] - res["image_only"][k][key] for k in folds
                      if res["proposed"][k][key] is not None and res["image_only"][k][key] is not None], float)
        paired[key] = {"mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
                       "n_proposed_lower": int((d < 0).sum()), "n_equal": int((d == 0).sum()),
                       "n_proposed_higher": int((d > 0).sum()), "n": int(len(d))}

    OUT.write_text(json.dumps({"per_fold": res, "summary": summary, "paired_proposed_minus_image_only": paired},
                              indent=2), encoding="utf-8")
    for v in summary:
        s = summary[v]
        print(f"{v:11s} best_epoch {s['best_epoch']['mean']:.1f}±{s['best_epoch']['std']:.1f} "
              f"| run {s['epochs_run']['mean']:.1f} | within0.5pp {s['epoch_within_0.5pp']['mean']:.1f} "
              f"| within0.1pp {s['epoch_within_0.1pp']['mean']:.1f} "
              f"| ep1 {s['val_acc_ep1']['mean']*100:.2f}% ep3 {s['val_acc_ep3']['mean']*100:.2f}% "
              f"ep5 {s['val_acc_ep5']['mean']*100:.2f}% | best {s['best_val_acc']['mean']*100:.2f}%")
    print("paired proposed - image_only:")
    for key, p in paired.items():
        print(f"  {key:20s} mean {p['mean_diff']:+.4f} (sd {p['std_diff']:.4f}) "
              f"lower/equal/higher {p['n_proposed_lower']}/{p['n_equal']}/{p['n_proposed_higher']}")
    print("per-fold best epoch proposed:", [res['proposed'][k]['best_epoch'] for k in folds])
    print("per-fold best epoch image   :", [res['image_only'][k]['best_epoch'] for k in folds])
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
