"""
GroupKFold counterpart of prepare_coco_labels.py: writes COCO annotation files for the Yoon et al.
reproduction on the arch-level GroupKFold split (ResNet/csv/features_groupkfold.csv) instead of the
old fixed train/val/test split. Because a GroupKFold subset draws arches from all three original
split directories, images are addressed as "{orig_split}/{jaw}/{image_name}" under
coco_dataset_cv/images/, where coco_dataset_cv/images/{orig_split}/{jaw} are NTFS junctions to
dataset/{orig_split}/images/{jaw} (nothing copied).

Outputs (coco_dataset_cv/):
  pool_train/annotations.json  cv_role=="pool" and cv_fold != VAL_FOLD  (single pool-trained model)
  pool_val/annotations.json    cv_role=="pool" and cv_fold == VAL_FOLD  (checkpoint selection only)
  test/annotations.json        cv_role=="test"                          (held-out test set)
  fold{k}_train / fold{k}_val  only with --per_fold (needed only if a full 10-fold Yoon CV is run)
Boxes/categories are built exactly as prepare_coco_labels.py does (GT polygon bbox, 24 FDI classes,
category_id = index into FDI_CLASSES), from each arch's own label JSON.

Usage:
    .venv/Scripts/python.exe comparison/yoon/prepare_coco_groupkfold.py [--per_fold]
    .venv/Scripts/python.exe comparison/yoon/prepare_coco_groupkfold.py --max_arches 30 --out_suffix _smoke  # smoke test
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

# Not imported from prepare_coco_labels.py: that module does `from config import PathConfig`,
# which resolves to THIS folder's mmdetection config.py (script dir comes first on sys.path)
# instead of the project-root config.py. The few helpers are repeated here verbatim instead.
YOON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = YOON_DIR.parent.parent           # .../CHAI/CHAI
DATASET_DIR = PROJECT_ROOT.parent / "dataset"   # .../CHAI/dataset
FDI_CLASSES = [q * 10 + d for q in (1, 2, 3, 4) for d in range(1, 7)]
FDI_TO_IDX = {n: i for i, n in enumerate(FDI_CLASSES)}


def junction(link_path, target_path):
    link_path = Path(link_path)
    if link_path.exists():
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
                   check=True, capture_output=True)


def poly_bbox(seg):
    if isinstance(seg[0], list) and len(seg[0]) == 2:
        poly = np.array(seg, dtype=float)
    else:
        poly = np.array(seg, dtype=float).reshape(-1, 2)
    return poly.min(axis=0), poly.max(axis=0)


CSV_PATH = PROJECT_ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
VAL_FOLD = 0


def load_arches():
    """{(orig_split, jaw, image_name): (cv_role, cv_fold)} for every arch, in CSV order."""
    arches = {}
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["orig_split"], row["jaw"], row["image_name"])
            if key not in arches:
                arches[key] = (row["cv_role"], int(row["cv_fold"]) if row["cv_fold"] not in ("", None) else -1)
    return arches


def arch_entry(split, jaw, image_name):
    """(image dict without id, [(category_id, x, y, w, h), ...]) or None if no usable GT."""
    stem = Path(image_name).stem
    with open(DATASET_DIR / split / "labels_json" / jaw / f"{stem}.json", encoding="utf-8") as f:
        data = json.load(f)
    boxes = []
    for t in data.get("tooth", []):
        fdi, seg = t.get("teeth_num"), t.get("segmentation", [])
        if fdi not in FDI_TO_IDX or not seg:
            continue
        (x0, y0), (x1, y1) = poly_bbox(seg)
        boxes.append((FDI_TO_IDX[fdi], float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
    if not boxes:
        return None
    with Image.open(DATASET_DIR / split / "images" / jaw / image_name) as img:
        w, h = img.size
    return {"file_name": f"{split}/{jaw}/{image_name}", "width": w, "height": h}, boxes


def write_coco(path, keys, cache):
    images, annotations = [], []
    for key in keys:
        entry = cache.get(key)
        if entry is None:
            continue
        img, boxes = entry
        image_id = len(images)
        images.append({"id": image_id, **img})
        for cat, x, y, bw, bh in boxes:
            annotations.append({"id": len(annotations), "image_id": image_id, "category_id": cat,
                                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations,
                   "categories": [{"id": i, "name": str(n)} for i, n in enumerate(FDI_CLASSES)]}, f)
    print(f"{path.parent.name}: {len(images)} images, {len(annotations)} boxes -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_fold", action="store_true")
    parser.add_argument("--max_arches", type=int, default=None, help="Smoke-test only.")
    parser.add_argument("--out_suffix", type=str, default="", help="Smoke-test only.")
    args = parser.parse_args()

    out_dir = YOON_DIR / f"coco_dataset_cv{args.out_suffix}"
    arches = load_arches()
    keys = list(arches)
    if args.max_arches:
        keys = keys[:args.max_arches]
    for split in ("train", "val", "test"):
        for jaw in ("lower", "upper"):
            junction(out_dir / "images" / split / jaw, DATASET_DIR / split / "images" / jaw)

    cache = {}
    for i, key in enumerate(keys):
        cache[key] = arch_entry(*key)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(keys)} arches read", flush=True)

    role = {k: arches[k] for k in keys}
    write_coco(out_dir / "pool_train" / "annotations.json",
               [k for k in keys if role[k][0] == "pool" and role[k][1] != VAL_FOLD], cache)
    write_coco(out_dir / "pool_val" / "annotations.json",
               [k for k in keys if role[k][0] == "pool" and role[k][1] == VAL_FOLD], cache)
    write_coco(out_dir / "test" / "annotations.json", [k for k in keys if role[k][0] == "test"], cache)
    if args.per_fold:
        for fold in range(10):
            write_coco(out_dir / f"fold{fold}_train" / "annotations.json",
                       [k for k in keys if role[k][0] == "pool" and role[k][1] != fold], cache)
            write_coco(out_dir / f"fold{fold}_val" / "annotations.json",
                       [k for k in keys if role[k][0] == "pool" and role[k][1] == fold], cache)
    (out_dir / "done.txt").write_text("done\n", encoding="utf-8")


if __name__ == "__main__":
    main()
