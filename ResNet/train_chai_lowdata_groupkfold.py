"""
Low-data experiment (advisor feedback 2026-11-25, todo 11-d): does the coordinate (meta-vector)
branch help more when training data is scarce?

For each (fraction, fold), a random subset of the fold's training GROUPS (aHash group_id, so
near-duplicate images stay together) is drawn with a fixed seed, and BOTH variants are trained on
exactly the same subset:
  - proposed   : ToothPositionClassifierNoTheta (image + coords), as train_chai_groupkfold.py
  - image_only : image branch only, as train_chai_branch_ablation_groupkfold.py
Validation (early stopping / checkpoint selection) uses the full validation fold, unchanged, so only
the amount of training data differs from the full-data CV runs. Hyperparameters, augmentation and
early stopping are identical to the full-data CV runs (Adam lr 1e-4, bs 128, patience 10).

After training, the best checkpoint's softmax outputs on the fixed held-out test set are saved
(same tooth order as evaluate_chai_groupkfold.load_test_arches) for evaluate_lowdata_groupkfold.py.

Outputs: ResNet/model_cv_lowdata/{variant}_p{pct}/fold{k}/{best.pth,checkpoint.pth,done.txt}
         ResNet/results_cv/lowdata/probs_{variant}_p{pct}_fold{k}.npy
         ResNet/results_cv/lowdata/subset_p{pct}_fold{k}.json   (sampled group ids / sizes)

Production scripts and outputs are left untouched.

Usage (loops fractions x folds x variants, skipping finished runs; resumable):
    .venv/Scripts/python.exe ResNet/train_chai_lowdata_groupkfold.py --fractions 0.01 0.05 0.10 0.25 --folds 0 1 2 3 4 --num_workers 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

TOOTH_DIR = Path(__file__).resolve().parent
if str(TOOTH_DIR) not in sys.path:
    sys.path.append(str(TOOTH_DIR))
from train_chai_groupkfold import ToothDatasetChaiCV  # noqa: E402
from train_chai_branch_ablation import build_model as build_ablation_model  # noqa: E402
from train_mirrored import ToothPositionClassifierNoTheta  # noqa: E402
import evaluate_chai_groupkfold as E  # noqa: E402

_root = TOOTH_DIR.parent
if str(_root) not in sys.path:
    sys.path.append(str(_root))
from config import PathConfig  # noqa: E402

PROJECT_ROOT = PathConfig.ROOT
CSV_PATH = PROJECT_ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
DATASET_DIR = PROJECT_ROOT.parent / "dataset"
MODEL_ROOT = TOOTH_DIR / "model_cv_lowdata"
OUT_DIR = TOOTH_DIR / "results_cv" / "lowdata"

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def safe_save(obj, path):
    """Write to a temp file, then atomically replace: a full disk can no longer leave a truncated,
    unloadable checkpoint behind (happened 2026-11-26)."""
    import os
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build(variant):
    if variant == "proposed":
        return ToothPositionClassifierNoTheta(num_classes=12)
    return build_ablation_model(variant, num_classes=12, pretrained=True)


def sample_groups(fold, fraction):
    """Fixed-seed sample of `fraction` of the training groups of this fold (shared by all variants)."""
    out = OUT_DIR / f"subset_p{round(fraction * 100):02d}_fold{fold}.json"
    if out.exists():
        return set(json.loads(out.read_text(encoding="utf-8"))["group_ids"])
    import csv
    groups = set()
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cv_role"] == "pool" and int(row["cv_fold"]) != fold:
                groups.add(row["group_id"])
    groups = sorted(groups)
    rng = np.random.default_rng(10_000 * fold + round(fraction * 1000))
    n = max(1, int(round(len(groups) * fraction)))
    chosen = sorted(rng.choice(groups, size=n, replace=False).tolist())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fold": fold, "fraction": fraction, "n_groups_total": len(groups),
                               "n_groups": n, "group_ids": chosen}), encoding="utf-8")
    return set(chosen)


def complete_arch_keys():
    """(orig_split, jaw, image_name) of training-pool arches with all 12 teeth (B2: complete-only training)."""
    import csv
    from collections import Counter
    counts = Counter()
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cv_role"] == "pool":
                counts[(r["orig_split"], r["jaw"], r["image_name"])] += 1
    return {k for k, c in counts.items() if c == 12}


def train_run(variant, fraction, fold, args, device, complete_keys=None):
    """fraction: group-subsampled low-data run; or, if complete_keys is given, a complete-arch-only
    run on the full training fold (tag 'complete', fraction ignored)."""
    pct = round(fraction * 100)
    tag = "complete" if complete_keys is not None else f"p{pct:02d}"
    run_dir = MODEL_ROOT / f"{variant}_{tag}" / f"fold{fold}"
    probs_path = OUT_DIR / f"probs_{variant}_{tag}_fold{fold}.npy"
    if (run_dir / "done.txt").exists() and probs_path.exists():
        print(f"[skip] {variant} {tag} fold{fold} already done")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, best_path = run_dir / "checkpoint.pth", run_dir / "best.pth"
    if complete_keys is not None:
        keep = lambda r: (r["orig_split"], r["jaw"], r["image_name"]) in complete_keys  # noqa: E731
    else:
        chosen = sample_groups(fold, fraction)
        keep = lambda r: r["group_id"] in chosen  # noqa: E731

    train_ds = ToothDatasetChaiCV(CSV_PATH, DATASET_DIR,
                                  lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) != fold and keep(r),
                                  transform=train_transform)
    val_ds = ToothDatasetChaiCV(CSV_PATH, DATASET_DIR,
                                lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) == fold,
                                transform=val_transform)
    print(f"\n=== {variant} | {tag} | fold {fold} | train teeth {len(train_ds)} | val teeth {len(val_ds)} ===", flush=True)
    kw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)

    torch.manual_seed(fold)
    model = build(variant).to(device)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    best_acc, no_improve, start, hist = 0.0, 0, 0, {"train_acc": [], "val_acc": [], "val_loss": []}
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state"]); optimizer.load_state_dict(c["optimizer_state"])
        start, best_acc, no_improve, hist = c["epoch"] + 1, c["best_acc"], c["epochs_no_improve"], c["hist"]
        print(f"resumed at epoch {start + 1} (best {best_acc:.4f}, {no_improve}/{args.patience})", flush=True)

    for epoch in range(start, args.epochs):
        if no_improve >= args.patience:
            break
        t0 = time.time()
        model.train()
        correct = total = 0
        for imgs, metas, labels in train_loader:
            imgs, metas, labels = imgs.to(device), metas.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs, metas)
            loss = criterion(torch.log(out + 1e-15), labels)
            loss.backward()
            optimizer.step()
            correct += (out.argmax(1) == labels).sum().item(); total += labels.numel()
        model.eval()
        vc = vt = 0; vl = 0.0
        with torch.no_grad():
            for imgs, metas, labels in val_loader:
                imgs, metas, labels = imgs.to(device), metas.to(device), labels.to(device)
                out = model(imgs, metas)
                vl += criterion(torch.log(out + 1e-15), labels).item() * labels.numel()
                vc += (out.argmax(1) == labels).sum().item(); vt += labels.numel()
        va = vc / vt
        hist["train_acc"].append(correct / total); hist["val_acc"].append(va); hist["val_loss"].append(vl / vt)
        if va > best_acc:
            best_acc, no_improve = va, 0
            safe_save(model.state_dict(), best_path)
        else:
            no_improve += 1
        safe_save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "best_acc": best_acc, "epochs_no_improve": no_improve, "hist": hist}, ckpt_path)
        print(f"[{variant} {tag} fold{fold}] ep {epoch + 1} train {correct / total:.4f} val {va:.4f} "
              f"(best {best_acc:.4f}, {no_improve}/{args.patience}) {time.time() - t0:.0f}s", flush=True)

    # test-set probabilities from the best checkpoint
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    flat = [row for _, _, rows in E.load_test_arches() for row in rows]
    loader = DataLoader(E.TestCropDataset(flat), batch_size=256, shuffle=False, num_workers=args.num_workers)
    probs = []
    with torch.no_grad():
        for imgs, metas in loader:
            probs.append(model(imgs.to(device), metas.to(device)).cpu().numpy())
    np.save(probs_path, np.concatenate(probs, 0))
    (run_dir / "done.txt").write_text(json.dumps({"best_val_acc": best_acc, "epochs_run": len(hist["val_acc"]),
                                                  "best_epoch": int(np.argmax(hist["val_acc"])) + 1}), encoding="utf-8")
    print(f"[{variant} {tag} fold{fold}] done: best val {best_acc:.4f}, saved {probs_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=["image_only", "proposed"])
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--complete_only", action="store_true",
                    help="B2: train on complete (12-tooth) training-pool arches only, full fold (ignores --fractions).")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.complete_only:
        keys = complete_arch_keys()
        for fold in args.folds:
            for variant in args.variants:
                train_run(variant, 1.0, fold, args, device, complete_keys=keys)
        return
    for fraction in args.fractions:
        for fold in args.folds:
            for variant in args.variants:
                train_run(variant, fraction, fold, args, device)


if __name__ == "__main__":
    main()
