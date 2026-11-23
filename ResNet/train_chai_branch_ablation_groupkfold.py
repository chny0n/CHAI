"""
GroupKFold variant of train_chai_branch_ablation.py: trains the image_only / meta_only branch-
ablation models (same architectures, imported from train_chai_branch_ablation.py) against one of
GroupKFold's 10 folds, with exactly the same data split, hyperparameters, augmentation, early
stopping and checkpoint/resume behavior as train_chai_groupkfold.py's full (both-branches)
Proposed model - so the ablation rows of tab:branch_ablation are directly comparable to the
Proposed CV numbers.

For --fold k (cv_role=="test" rows are never used here - see evaluate script):
  - train = rows where cv_role=="pool" and cv_fold != k
  - val   = rows where cv_role=="pool" and cv_fold == k

meta_only never looks at the image, so its dataset skips reading the crop entirely and returns a
1-element placeholder tensor instead (identical training result, but without ~680K JPEG decodes
per epoch). image_only reads the same precrop cache as the Proposed CV run.

train_chai_branch_ablation.py and train_chai_groupkfold.py and their outputs are left untouched;
this writes to ResNet/model_cv_{variant}/fold{k}/ and ResNet/runs_cv_{variant}/fold{k}/.

Usage:
    .venv/Scripts/python.exe ResNet/train_chai_branch_ablation_groupkfold.py --variant image_only --fold 0
    .venv/Scripts/python.exe ResNet/train_chai_branch_ablation_groupkfold.py --variant meta_only   # all 10 folds
"""
import sys
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tooth_dir = Path(__file__).resolve().parent
if str(tooth_dir) not in sys.path:
    sys.path.append(str(tooth_dir))
from train_chai_groupkfold import ToothDatasetChaiCV  # noqa: E402
from train_chai_branch_ablation import build_model  # noqa: E402

_bootstrap_root = Path(__file__).resolve().parent.parent
if str(_bootstrap_root) not in sys.path:
    sys.path.append(str(_bootstrap_root))
from config import PathConfig
project_root = PathConfig.ROOT


class ToothDatasetMetaOnlyCV(ToothDatasetChaiCV):
    """Same rows/labels/meta-vector as ToothDatasetChaiCV, but never opens the crop image -
    meta_only's forward pass ignores it, so a placeholder tensor keeps the (img, meta, label)
    batch signature without the I/O."""

    def __getitem__(self, idx):
        row = self.rows[idx]
        meta = torch.tensor([
            float(row['x1']), float(row['y1']), float(row['x2']), float(row['y2']),
        ], dtype=torch.float32)
        return torch.zeros(1), meta, int(row['class12'])


def train_one_fold(variant, fold, dataset_dir, csv_path, model_save_path, runs_dir, epochs, batch_size, lr,
                   patience=10, resume=False, max_rows=None, num_workers=0, pretrained=True):
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(runs_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(model_save_path).parent / "checkpoint.pth"

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    def is_train_row(row):
        return row['cv_role'] == 'pool' and int(row['cv_fold']) != fold

    def is_val_row(row):
        return row['cv_role'] == 'pool' and int(row['cv_fold']) == fold

    dataset_cls = ToothDatasetMetaOnlyCV if variant == "meta_only" else ToothDatasetChaiCV

    print(f"\n=== {variant} | Fold {fold} ===")
    print(f"Loading train rows from: {csv_path} (cv_role=pool, cv_fold != {fold})")
    train_dataset = dataset_cls(csv_path, dataset_dir, is_train_row, transform=train_transform, max_rows=max_rows)
    print(f"Loading val rows from: {csv_path} (cv_role=pool, cv_fold == {fold})")
    val_dataset = dataset_cls(csv_path, dataset_dir, is_val_row, transform=val_transform, max_rows=max_rows)

    train_size = len(train_dataset)
    val_size = len(val_dataset)
    if train_size == 0 or val_size == 0:
        print("Error: empty train or val dataset.")
        return
    print(f"Train size: {train_size} | Val size: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True, persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=True, persistent_workers=(num_workers > 0))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(variant, num_classes=12, pretrained=pretrained)
    model = model.to(device)
    print(f"Variant: {variant} | Total params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    epochs_no_improve = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    train_f1s, val_f1s = [], []
    start_epoch = 0

    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["best_acc"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        train_losses, val_losses = ckpt["train_losses"], ckpt["val_losses"]
        train_accs, val_accs = ckpt["train_accs"], ckpt["val_accs"]
        train_f1s, val_f1s = ckpt["train_f1s"], ckpt["val_f1s"]
        print(f"Resumed from {checkpoint_path}: starting at epoch {start_epoch + 1}, "
              f"best Val Acc so far {best_acc:.4f}, {epochs_no_improve}/{patience} epochs without improvement.")
    elif resume:
        print(f"--resume passed but no checkpoint found at {checkpoint_path}; starting fresh.")

    print(f"\nStarting CHAI branch-ablation ({variant}, GroupKFold fold {fold}) training...")
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        running_corrects = 0
        train_preds, train_labels_list = [], []

        for inputs, metas, labels in train_loader:
            inputs, metas, labels = inputs.to(device), metas.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs, metas)
            _, preds = torch.max(outputs, 1)
            loss = criterion(torch.log(outputs + 1e-15), labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            train_preds.extend(preds.cpu().numpy())
            train_labels_list.extend(labels.cpu().numpy())

        epoch_loss = running_loss / train_size
        epoch_acc = running_corrects.double() / train_size
        epoch_f1 = f1_score(train_labels_list, train_preds, average='macro')
        train_losses.append(epoch_loss); train_accs.append(epoch_acc.item()); train_f1s.append(epoch_f1)

        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_preds, val_labels_list = [], []
        with torch.no_grad():
            for inputs, metas, labels in val_loader:
                inputs, metas, labels = inputs.to(device), metas.to(device), labels.to(device)
                outputs = model(inputs, metas)
                _, preds = torch.max(outputs, 1)
                loss = criterion(torch.log(outputs + 1e-15), labels)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                val_preds.extend(preds.cpu().numpy())
                val_labels_list.extend(labels.cpu().numpy())

        val_epoch_loss = val_loss / val_size
        val_epoch_acc = val_corrects.double() / val_size
        val_epoch_f1 = f1_score(val_labels_list, val_preds, average='macro')
        val_losses.append(val_epoch_loss); val_accs.append(val_epoch_acc.item()); val_f1s.append(val_epoch_f1)

        epoch_elapsed = time.time() - epoch_start
        print(f"[{variant} fold {fold}] Epoch {epoch+1}/{epochs} | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} F1: {epoch_f1:.4f} | "
              f"Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f} F1: {val_epoch_f1:.4f} | "
              f"Time: {epoch_elapsed:.1f}s")

        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"  --> Saved new best model to {model_save_path} (Val Acc: {best_acc:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"  --> No improvement in Val Accuracy for {epochs_no_improve}/{patience} epochs.")

        torch.save({
            "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "best_acc": best_acc, "epochs_no_improve": epochs_no_improve,
            "train_losses": train_losses, "val_losses": val_losses,
            "train_accs": train_accs, "val_accs": val_accs,
            "train_f1s": train_f1s, "val_f1s": val_f1s,
        }, checkpoint_path)

        if epochs_no_improve >= patience:
            print(f"\n[{variant} fold {fold}] Early stopping triggered at epoch {epoch+1} (no Val Accuracy improvement for {patience} epochs).")
            break

    print(f"\n[{variant} fold {fold}] Training completed. Best Validation Accuracy: {best_acc:.4f}")

    epochs_range = range(1, len(train_losses) + 1)
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(epochs_range, train_losses, label='Train Loss', marker='o')
    plt.plot(epochs_range, val_losses, label='Val Loss', marker='o')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(f'Loss History ({variant}, fold {fold})'); plt.legend()
    plt.subplot(1, 3, 2)
    plt.plot(epochs_range, train_accs, label='Train Acc', marker='o')
    plt.plot(epochs_range, val_accs, label='Val Acc', marker='o')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title(f'Accuracy History ({variant}, fold {fold})'); plt.legend()
    plt.subplot(1, 3, 3)
    plt.plot(epochs_range, train_f1s, label='Train F1', marker='o')
    plt.plot(epochs_range, val_f1s, label='Val F1', marker='o')
    plt.xlabel('Epoch'); plt.ylabel('F1-Score (Macro)'); plt.title(f'F1-Score History ({variant}, fold {fold})'); plt.legend()
    plt.tight_layout()
    plot_path = Path(runs_dir) / "metrics_history.png"
    plt.savefig(plot_path); plt.close()
    print(f"[{variant} fold {fold}] Saved metric plots to {plot_path.resolve()}")


def main():
    dataset_dir = project_root.parent / "dataset"
    csv_path = project_root / "ResNet" / "csv" / "features_groupkfold.csv"

    parser = argparse.ArgumentParser(description="Train a CHAI branch-ablation variant under GroupKFold CV.")
    parser.add_argument("--variant", type=str, required=True, choices=["image_only", "meta_only"])
    parser.add_argument("--dataset_dir", type=str, default=str(dataset_dir))
    parser.add_argument("--csv_path", type=str, default=str(csv_path))
    parser.add_argument("--fold", type=int, default=None, help="Run just this fold (0-9); omit to loop all 10 sequentially.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Smoke-test only: cap train/val rows at this many (per split).")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker processes; 2 is the setting proven stable for the "
                             "Proposed CV run on this machine (4 ran out of RAM).")
    parser.add_argument("--model_root", type=str, default=None,
                        help="Override the output model root (default: ResNet/model_cv_{variant}).")
    parser.add_argument("--runs_root", type=str, default=None,
                        help="Override the output runs root (default: ResNet/runs_cv_{variant}).")

    args = parser.parse_args()
    model_root = Path(args.model_root) if args.model_root else project_root / "ResNet" / f"model_cv_{args.variant}"
    runs_root = Path(args.runs_root) if args.runs_root else project_root / "ResNet" / f"runs_cv_{args.variant}"
    folds = [args.fold] if args.fold is not None else list(range(10))

    for fold in folds:
        train_one_fold(
            variant=args.variant,
            fold=fold,
            dataset_dir=args.dataset_dir,
            csv_path=args.csv_path,
            model_save_path=model_root / f"fold{fold}" / "best.pth",
            runs_dir=runs_root / f"fold{fold}",
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
            resume=args.resume, max_rows=args.max_rows, num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
        )


if __name__ == "__main__":
    main()
