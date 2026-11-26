"""
5-fold patient-level CV training of the CHAI numbering model on IOP-Compass (clinical), 16 classes
(local quadrant x digit 1-8). Hyperparameters identical to the AIHub GroupKFold runs
(Adam lr 1e-4, batch 128, early stopping patience 10 on validation accuracy, ColorJitter aug).

For fold k (folds from iop/build_iop_dataset.py):
  test  = patients in fold k (never touched during training / model selection)
  val   = 10% of the remaining patients (fixed seed = k), used only for early stopping
  train = the rest
After training, the best checkpoint's softmax on the test fold is saved with the matching row ids
for iop/evaluate_iop_kfold.py.

Outputs: iop/model_kfold/{variant}/fold{k}/{best.pth,checkpoint.pth,done.txt}
         iop/results/probs_{variant}_fold{k}.npy + rows_{variant}_fold{k}.json

Usage:
    .venv/Scripts/python.exe -u iop/train_iop_kfold.py --variants proposed --folds 0 1 2 3 4 --num_workers 0
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.append(str(ROOT / "ResNet"))
from train_mirrored import ToothPositionClassifierNoTheta  # noqa: E402
from train_chai_branch_ablation import build_model as build_ablation_model  # noqa: E402

CSV_PATH = IOP_DIR / "csv" / "features_iop.csv"
CROP_DIR = IOP_DIR / "cropped_tooth"
MODEL_ROOT = IOP_DIR / "model_kfold"
OUT_DIR = IOP_DIR / "results"
N_CLASSES = 16

train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ColorJitter(brightness=0.2, contrast=0.2),
                               transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_rows():
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["row_id"] = i
    return rows


class IOPTeeth(Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(CROP_DIR / r["crop"]).convert("RGB")
        meta = torch.tensor([float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])], dtype=torch.float32)
        return self.tf(img), meta, int(r["class16"])


def build(variant):
    if variant == "proposed":
        return ToothPositionClassifierNoTheta(num_classes=N_CLASSES)
    return build_ablation_model(variant, num_classes=N_CLASSES, pretrained=True)


def safe_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def split_fold(rows, k):
    pool_p = sorted({r["patient_id"] for r in rows if int(r["fold"]) != k})
    rng = np.random.default_rng(k)
    val_p = set(rng.choice(pool_p, size=max(1, round(0.1 * len(pool_p))), replace=False).tolist())
    test = [r for r in rows if int(r["fold"]) == k]
    val = [r for r in rows if int(r["fold"]) != k and r["patient_id"] in val_p]
    train = [r for r in rows if int(r["fold"]) != k and r["patient_id"] not in val_p]
    return train, val, test


def run(variant, k, rows, args, device):
    rdir = MODEL_ROOT / variant / f"fold{k}"
    probs_path = OUT_DIR / f"probs_{variant}_fold{k}.npy"
    if (rdir / "done.txt").exists() and probs_path.exists():
        print(f"[skip] {variant} fold{k}"); return
    rdir.mkdir(parents=True, exist_ok=True); OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = split_fold(rows, k)
    print(f"\n=== IOP {variant} fold {k} | train {len(train)} / val {len(val)} / test {len(test)} teeth ===", flush=True)
    kw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    tl = DataLoader(IOPTeeth(train, train_tf), batch_size=args.batch_size, shuffle=True, **kw)
    vl = DataLoader(IOPTeeth(val, eval_tf), batch_size=args.batch_size, shuffle=False, **kw)
    torch.manual_seed(k)
    model = build(variant).to(device)
    crit, opt = nn.NLLLoss(), optim.Adam(model.parameters(), lr=args.lr)
    ckpt, best_p = rdir / "checkpoint.pth", rdir / "best.pth"
    best, bad, start, hist = 0.0, 0, 0, []
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, bad, start, hist = c["best_acc"], c["bad"], c["epoch"] + 1, c["hist"]
        print(f"resumed at epoch {start + 1}", flush=True)
    for ep in range(start, args.epochs):
        if bad >= args.patience:
            break
        t0 = time.time(); model.train(); cor = tot = 0
        for x, m, y in tl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad(); out = model(x, m)
            loss = crit(torch.log(out + 1e-15), y); loss.backward(); opt.step()
            cor += (out.argmax(1) == y).sum().item(); tot += y.numel()
        model.eval(); vc = vt = 0
        with torch.no_grad():
            for x, m, y in vl:
                out = model(x.to(device), m.to(device))
                vc += (out.argmax(1).cpu() == y).sum().item(); vt += y.numel()
        va = vc / vt; hist.append(va)
        if va > best:
            best, bad = va, 0; safe_save(model.state_dict(), best_p)
        else:
            bad += 1
        safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                   "best_acc": best, "bad": bad, "hist": hist}, ckpt)
        print(f"[IOP {variant} fold{k}] ep {ep + 1} train {cor / tot:.4f} val {va:.4f} (best {best:.4f}, {bad}/{args.patience}) "
              f"{time.time() - t0:.0f}s", flush=True)

    model.load_state_dict(torch.load(best_p, map_location=device)); model.eval()
    probs = []
    with torch.no_grad():
        for x, m, _ in DataLoader(IOPTeeth(test, eval_tf), batch_size=256, shuffle=False, num_workers=args.num_workers):
            probs.append(model(x.to(device), m.to(device)).cpu().numpy())
    np.save(probs_path, np.concatenate(probs))
    (OUT_DIR / f"rows_{variant}_fold{k}.json").write_text(json.dumps([r["row_id"] for r in test]), encoding="utf-8")
    (rdir / "done.txt").write_text(json.dumps({"best_val_acc": best, "epochs_run": len(hist),
                                               "best_epoch": int(np.argmax(hist)) + 1}), encoding="utf-8")
    print(f"[IOP {variant} fold{k}] done: best val {best:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["proposed"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    for v in args.variants:
        for k in args.folds:
            run(v, k, rows, args, device)


if __name__ == "__main__":
    main()
