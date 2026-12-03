"""
SegmentAnyTooth (SAT; Nguyen et al., J Dent Sci 2025) RE-TRAINED on IOP-Compass, same 5 patient-level folds
and validation patients as every other model here (user decision 2026-11-26 "B"). SAT's repository holds
inference code only, so its numbering stage is reimplemented from the paper's "Model training" section:

  - YOLO11 nano DETECTOR, one model per occlusal view (upper, lower), each with that jaw's 16 FDI classes
    (upper 11-18, 21-28; lower 31-38, 41-48); class names are the FDI numbers so the SAT inference code
    (int(name[-2:])) and iop/e2e_aihub_iop.SATDet read them unchanged
  - input 1024 x 1024, batch 16, max 2000 epochs, early stopping after 300 epochs without improvement
  - Ultralytics horizontal flip OFF (fliplr=0); instead every training photo is ALSO added flipped with
    its tooth numbers swapped between sides (11<->21 ... 38<->48), as in the paper
  - Not stated in the paper, so Ultralytics defaults are kept: COCO-pretrained yolo11n.pt, optimizer
    "auto", default augmentations other than fliplr, default fitness for early stopping
  - The paper describes no validation split; early stopping uses this repo's validation patients
  - Light HQ-SAM refines masks only and never changes a tooth number, so it is not retrained

Disk: the flipped copies are stored already resized to the 1024 training size (long side, INTER_AREA,
as Ultralytics' own loader), originals are hard links -> ~2-3 GB instead of ~19 GB.

Data:    iop/sat_data/{images,labels}/ ; iop/sat_data/{jaw}_fold{k}/{train,val}.txt + data.yaml
Outputs: iop/runs_sat/{jaw}_fold{k}/weights/best.pt (resumable; done.txt marker)
Usage:   .venv/Scripts/python.exe -u iop/sat_train_iop_kfold.py [--folds 0 1 2 3 4] [--build_only]
         [--epochs N --patience N   (smoke test only)]
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
DET = IOP_DIR / "det_data"
DATA = IOP_DIR / "sat_data"
RUNS = IOP_DIR / "runs_sat"
IMGSZ = 1024
import sys  # noqa: E402
sys.path.insert(0, str(IOP_DIR))
from prepare_iop_detection_data import split_patients  # noqa: E402

CLASSES = {"upper": [q * 10 + d for q in (1, 2) for d in range(1, 9)],
           "lower": [q * 10 + d for q in (3, 4) for d in range(1, 9)]}
SWAP = {1: 2, 2: 1, 3: 4, 4: 3}


def flip_fdi(f):
    return SWAP[f // 10] * 10 + f % 10


def build_data():
    (DATA / "images").mkdir(parents=True, exist_ok=True); (DATA / "labels").mkdir(parents=True, exist_ok=True)
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    for key, v in gt.items():
        pid, jaw = key.split("|")
        cls = {f: i for i, f in enumerate(CLASSES[jaw])}
        stem = f"{pid}_{jaw}"
        dst, dstf = DATA / "images" / f"{stem}.png", DATA / "images" / f"{stem}_flip.png"
        labp, labf = DATA / "labels" / f"{stem}.txt", DATA / "labels" / f"{stem}_flip.txt"
        if dst.exists() and dstf.exists() and labp.exists() and labf.exists():
            continue
        if not dst.exists():
            os.link(DET / v["file"], dst)
        img = cv2.imread(str(DET / v["file"]))
        h, w = img.shape[:2]
        lines, linesf = [], []
        for f, (x1, y1, x2, y2) in ((int(f), b) for f, b in v["boxes"].items()):
            cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{cls[f]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            linesf.append(f"{cls[flip_fdi(f)]} {1 - cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        labp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        labf.write_text("\n".join(linesf) + "\n", encoding="utf-8")
        if not dstf.exists():
            r = IMGSZ / max(h, w)
            small = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA) if r < 1 else img
            cv2.imwrite(str(dstf), cv2.flip(small, 1))
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for k in range(5):
        tr, va, _ = split_patients(rows, k)
        for jaw in ("upper", "lower"):
            fd = DATA / f"{jaw}_fold{k}"; fd.mkdir(exist_ok=True)
            img = lambda p, s="": (DATA / "images" / f"{p}_{jaw}{s}.png").as_posix()  # noqa: E731
            (fd / "train.txt").write_text("\n".join(x for p in sorted(tr) for x in (img(p), img(p, "_flip"))) + "\n", encoding="utf-8")
            (fd / "val.txt").write_text("\n".join(img(p) for p in sorted(va)) + "\n", encoding="utf-8")
            names = "\n".join(f"  {i}: '{c}'" for i, c in enumerate(CLASSES[jaw]))
            (fd / "data.yaml").write_text(f"path: {fd.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n", encoding="utf-8")


def train(k, jaw, epochs, patience):
    from ultralytics import YOLO
    name = f"{jaw}_fold{k}"
    run = name if (epochs, patience) == (2000, 300) else f"{name}_smoke"  # smoke runs never mark the real one done
    rd = RUNS / run
    if (rd / "done.txt").exists():
        return
    last = rd / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(ROOT / "YOLO" / "yolo11n.pt")).train(
            data=str(DATA / name / "data.yaml"), imgsz=IMGSZ, batch=16, epochs=epochs, patience=patience,
            fliplr=0.0, device=0, workers=0, project=str(RUNS), name=run, exist_ok=True, seed=0)
    (rd / "done.txt").write_text("done\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--jaws", nargs="+", default=["upper", "lower"])
    ap.add_argument("--build_only", action="store_true")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=300)
    args = ap.parse_args()
    build_data()
    if args.build_only:
        print("SAT data built:", DATA); return
    for k in args.folds:
        for jaw in args.jaws:
            print(f"\n=== SAT (retrained) {jaw} fold {k} ===", flush=True)
            train(k, jaw, args.epochs, args.patience)


if __name__ == "__main__":
    main()
