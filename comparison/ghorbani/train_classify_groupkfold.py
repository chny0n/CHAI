"""
GroupKFold variant of train_classify_fast.py (Ghorbani Stage 2, YOLOv8n-cls 24-class FDI
classifier on precropped teeth): trains one fold's classifier on the same arch-level GroupKFold
split the Proposed model uses (ResNet/csv/features_groupkfold.csv):
  - train = rows with cv_role=="pool" and cv_fold != k
  - val   = rows with cv_role=="pool" and cv_fold == k
(cv_role=="test" rows are the fixed held-out test set - never used here.)

Only Stage 2 is cross-validated, mirroring the Proposed model's CV (which retrains only its
classifier and is scored on GT crops); the class-agnostic Stage 1 detector
(runs/detect-4/weights/best.pt) is kept fixed and shared by every fold at evaluation time.

Each row's own orig_split locates its crop in the precrop cache
(ResNet/cropped_tooth/{orig_split}/{jaw}/{stem}_{fdi_number}.jpg), exactly like
ResNet/train_chai_groupkfold.py. Model, transforms and hyperparameters are train_classify_fast.py's
(128x128, Adam lr 1e-4, batch 64, fixed 40 epochs, no early stop, best-by-val-acc checkpoint).
Unlike train_classify_fast.py it uses num_workers=2 (the stable setting on this machine for the
Proposed CV runs) and saves a per-epoch checkpoint so --resume can continue an interrupted fold.

Outputs: comparison/ghorbani/model_cv/fold{k}/classify_best.pth (+ checkpoint.pth),
comparison/ghorbani/runs_cv/classify_fold{k}/classify_history.json (written only once all epochs
finish - run_ghorbani_groupkfold_chain.ps1 uses it as the fold-done marker).

Usage:
    .venv/Scripts/python.exe comparison/ghorbani/train_classify_groupkfold.py --fold 0 [--resume] [--num_workers 2]
    .venv/Scripts/python.exe comparison/ghorbani/train_classify_groupkfold.py --fold 0 --max_rows 512 --epochs 1 --device cpu --num_workers 0 --out_suffix _smoke  # smoke test
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

GHORBANI_DIR = Path(__file__).resolve().parent
if str(GHORBANI_DIR) not in sys.path:
    sys.path.append(str(GHORBANI_DIR))
from train_classify import FDI_CLASSES, FDI_TO_IDX, IMG_SIZE, PROJECT_ROOT, build_model, run_epoch  # noqa: E402

CSV_PATH = PROJECT_ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
CROP_CACHE_DIR = PROJECT_ROOT / "ResNet" / "cropped_tooth"
MODEL_CV_DIR = GHORBANI_DIR / "model_cv"
RUNS_CV_DIR = GHORBANI_DIR / "runs_cv"


class GhorbaniToothDatasetCV(Dataset):
    """(img_tensor, class_idx) over the CSV rows role_filter keeps, read from the precrop cache."""

    def __init__(self, role_filter, transform=None, max_rows=None):
        self.transform = transform
        self.items = []  # (orig_split, jaw, stem, fdi_number, class_idx)
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fdi_number = int(row["fdi_number"])
                if fdi_number not in FDI_TO_IDX or not role_filter(row):
                    continue
                self.items.append((row["orig_split"], row["jaw"], Path(row["image_name"]).stem,
                                   fdi_number, FDI_TO_IDX[fdi_number]))
                if max_rows is not None and len(self.items) >= max_rows:
                    break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        orig_split, jaw, stem, fdi_number, class_idx = self.items[idx]
        image = Image.open(CROP_CACHE_DIR / orig_split / jaw / f"{stem}_{fdi_number}.jpg").convert("RGB")
        img_tensor = self.transform(image) if self.transform else transforms.ToTensor()(image)
        return img_tensor, class_idx


def main():
    parser = argparse.ArgumentParser(description="Train Ghorbani's Stage 2 classifier for one GroupKFold fold.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max_rows", type=int, default=None, help="Smoke-test only.")
    parser.add_argument("--out_suffix", type=str, default="", help="Smoke-test only: keep outputs apart.")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    fold = args.fold
    model_dir = MODEL_CV_DIR / f"fold{fold}{args.out_suffix}"
    runs_dir = RUNS_CV_DIR / f"classify_fold{fold}{args.out_suffix}"
    model_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    best_path, ckpt_path = model_dir / "classify_best.pth", model_dir / "checkpoint.pth"
    print(f"=== Ghorbani classifier | GroupKFold fold {fold} | device {device} ===")

    # Same transforms as train_classify.py / train_classify_fast.py (no horizontal flip - it
    # would swap the tooth's apparent side and corrupt the FDI label).
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = GhorbaniToothDatasetCV(lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) != fold,
                                      train_transform, args.max_rows)
    val_ds = GhorbaniToothDatasetCV(lambda r: r["cv_role"] == "pool" and int(r["cv_fold"]) == fold,
                                    eval_transform, args.max_rows)
    print(f"train: {len(train_ds)} / val: {len(val_ds)} tooth crops ({len(FDI_CLASSES)} classes)")
    persistent = args.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, persistent_workers=persistent)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True, persistent_workers=persistent)

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    best_acc, start_epoch = 0.0, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "train_f1": [], "val_f1": []}
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch, best_acc, history = ckpt["epoch"] + 1, ckpt["best_acc"], ckpt["history"]
        print(f"Resumed from {ckpt_path}: starting at epoch {start_epoch + 1}, best Val Acc so far {best_acc:.4f}")
    elif args.resume:
        print(f"--resume passed but no checkpoint at {ckpt_path}; starting fresh.")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, device, criterion, optimizer,
                                                    log_every=2000, tag="Train")
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, device, criterion, optimizer=None,
                                              log_every=2000, tag="Val")
        for key, val in zip(history, (train_loss, val_loss, train_acc, val_acc, train_f1, val_f1)):
            history[key].append(val)
        print(f"[ghorbani fold {fold}] Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} "
              f"F1: {train_f1:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
              f"Time: {time.time() - t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"  --> Saved new best model to {best_path} (Val Acc: {best_acc:.4f})")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "best_acc": best_acc, "history": history}, ckpt_path)

    with open(runs_dir / "classify_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[ghorbani fold {fold}] Training completed. Best Validation Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
