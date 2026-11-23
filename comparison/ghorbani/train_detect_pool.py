"""
Retrains Ghorbani's Stage 1 class-agnostic YOLOv8n tooth detector ONCE on the GroupKFold pool only,
so the detector shared by every CV fold has never seen a held-out test arch (the original
runs/detect-4 detector was trained on the old fixed split's train images, some of which are in the
GroupKFold test set). Split (ResNet/csv/features_groupkfold.csv, arch level):
  - train = cv_role=="pool" and cv_fold != 0
  - val   = cv_role=="pool" and cv_fold == 0   (only for ultralytics' best.pt selection)
  - cv_role=="test" arches are excluded entirely.
Only the Stage 2 classifier is cross-validated per fold (train_classify_groupkfold.py), mirroring
the Proposed model's CV; this detector is shared by all folds at evaluation time.

Images/labels are the ones prepare_detect_labels.py already set up under
comparison/ghorbani/detect_dataset/{orig_split}/{images,labels}/{jaw}/ (junctioned images + bbox
.txt labels) - nothing is copied; this script only writes image-list files and a data.yaml under
detect_dataset/cv_pool/. Training arguments are identical to train_detect.py's (640, 10 epochs,
batch 64, lr0 1e-4, workers=0).

Outputs: comparison/ghorbani/runs_cv/detect_pool/weights/{best,last}.pt + done.txt marker (used by
run_ghorbani_groupkfold_chain.ps1). --resume continues an interrupted run from weights/last.pt.

Usage:
    .venv/Scripts/python.exe comparison/ghorbani/train_detect_pool.py [--resume]
    .venv/Scripts/python.exe comparison/ghorbani/train_detect_pool.py --max_images 16 --epochs 1 --device cpu --name_suffix _smoke  # smoke test
"""
import argparse
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

GHORBANI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GHORBANI_DIR.parent.parent
CSV_PATH = PROJECT_ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
DETECT_DATASET = GHORBANI_DIR / "detect_dataset"
RUNS_CV_DIR = GHORBANI_DIR / "runs_cv"
VAL_FOLD = 0


def pool_image_lists(max_images=None):
    """Unique pool arches as absolute image paths through detect_dataset's junctions, split into
    train (cv_fold != VAL_FOLD) / val (cv_fold == VAL_FOLD). Arches without a label file are skipped."""
    train, val, seen = [], [], set()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cv_role"] != "pool":
                continue
            key = (row["orig_split"], row["jaw"], row["image_name"])
            if key in seen:
                continue
            seen.add(key)
            split, jaw, name = key
            if not (DETECT_DATASET / split / "labels" / jaw / (Path(name).stem + ".txt")).exists():
                continue
            path = (DETECT_DATASET / split / "images" / jaw / name).as_posix()
            (val if int(row["cv_fold"]) == VAL_FOLD else train).append(path)
    if max_images:
        train, val = train[:max_images], val[:max(1, max_images // 4)]
    return train, val


def write_yaml(train, val, suffix=""):
    out = DETECT_DATASET / f"cv_pool{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\nnc: 1\nnames: ['tooth']\n",
        encoding="utf-8",
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Train Ghorbani's Stage 1 detector once on the GroupKFold pool.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max_images", type=int, default=None, help="Smoke-test only.")
    parser.add_argument("--name_suffix", type=str, default="", help="Smoke-test only: keep runs apart.")
    args = parser.parse_args()

    name = f"detect_pool{args.name_suffix}"
    run_dir = RUNS_CV_DIR / name
    done = run_dir / "done.txt"
    if done.exists():
        print(f"{done} exists - pool detector already trained.")
        return

    last = run_dir / "weights" / "last.pt"
    if args.resume and last.exists():
        print(f"Resuming pool detector from {last}")
        YOLO(str(last)).train(resume=True)
    else:
        train, val = pool_image_lists(args.max_images)
        print(f"Pool detector: {len(train)} train / {len(val)} val arch images (test arches excluded)")
        kwargs = dict(
            data=str(write_yaml(train, val, args.name_suffix)), imgsz=640, epochs=args.epochs,
            batch=args.batch, lr0=0.0001, project=str(RUNS_CV_DIR), name=name, exist_ok=True,
            workers=0,  # same Windows spawn-MemoryError reason as train_detect.py
        )
        if args.device:
            kwargs["device"] = args.device
        YOLO("yolov8n.pt").train(**kwargs)

    if not (run_dir / "weights" / "best.pt").exists():
        sys.exit(f"Training ended without {run_dir / 'weights' / 'best.pt'}")
    done.write_text("done\n", encoding="utf-8")
    print(f"Pool detector done: {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
