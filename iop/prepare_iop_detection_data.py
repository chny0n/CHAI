"""
Torch-free data preparation for the IOP-Compass baselines (Ghorbani et al., Yoon et al.), using the
SAME 5 patient-level folds and per-fold validation patients as iop/train_iop_kfold.py.

  iop/det_data/images/{Patient}_{jaw}.png   hard links to the original occlusal PNGs (no extra space)
  iop/det_data/labels/{Patient}_{jaw}.txt   YOLO single-class 'tooth' boxes (Ghorbani Stage 1)
  iop/det_data/fold{k}/{train,val}.txt + data.yaml     detector split for fold k
  iop/det_data/coco/fold{k}_{train,val,test}.json      COCO, 32 FDI classes 11-18 ... 41-48 (Yoon)
Boxes are the contour bounding boxes (as for the AIHub baselines: GT polygon bbox, no padding).

Usage:
    .venv/Scripts/python.exe iop/prepare_iop_detection_data.py
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.insert(0, str(IOP_DIR))
from data_paths import IMAGE_BASE as DATA_ROOT  # noqa: E402  (base of features_iop.csv image_path)
OUT = IOP_DIR / "det_data"
FDI32 = [q * 10 + d for q in (1, 2, 3, 4) for d in range(1, 9)]
FDI_TO_IDX = {n: i for i, n in enumerate(FDI32)}

sys.path.append(str(IOP_DIR))


def split_patients(rows, k):
    """Same logic as train_iop_kfold.split_fold (numpy RNG seeded with k), without importing torch."""
    import numpy as np
    pool_p = sorted({r["patient_id"] for r in rows if int(r["fold"]) != k})
    rng = np.random.default_rng(k)
    val_p = set(rng.choice(pool_p, size=max(1, round(0.1 * len(pool_p))), replace=False).tolist())
    test_p = {r["patient_id"] for r in rows if int(r["fold"]) == k}
    return set(pool_p) - val_p, val_p, test_p


def main():
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    arches = defaultdict(list)
    for i, r in enumerate(rows):
        r["row_id"] = i
        arches[(r["patient_id"], r["jaw"])].append(r)

    (OUT / "images").mkdir(parents=True, exist_ok=True); (OUT / "labels").mkdir(parents=True, exist_ok=True)
    images = {}
    for (pid, jaw), rs in arches.items():
        name = f"{pid}_{jaw}"
        src = DATA_ROOT / rs[0]["image_path"]
        dst = OUT / "images" / f"{name}.png"
        if not dst.exists():
            os.link(src, dst)
        w, h = int(rs[0]["img_w"]), int(rs[0]["img_h"])
        js = json.load(open(str(src)[:-4] + ".json", encoding="utf-8"))
        boxes = {}
        for t in js["teeth"]:
            xs = [p[0] for p in t["contour"]]; ys = [p[1] for p in t["contour"]]
            boxes[int(t["FDI_NUM"])] = (min(xs), min(ys), max(xs), max(ys))
        lines = [f"0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}"
                 for b in boxes.values()]
        (OUT / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        images[(pid, jaw)] = {"file": f"images/{name}.png", "w": w, "h": h, "boxes": boxes,
                              "row_ids": {int(r["fdi_number"]): r["row_id"] for r in rs}}

    (OUT / "coco").mkdir(exist_ok=True)
    (OUT / "gt_index.json").write_text(json.dumps({f"{p}|{j}": {"file": v["file"], "boxes": {str(k): b for k, b in v["boxes"].items()},
                                                               "row_ids": {str(k): r for k, r in v["row_ids"].items()}}
                                                  for (p, j), v in images.items()}), encoding="utf-8")
    for k in range(5):
        tr, va, te = split_patients(rows, k)
        fd = OUT / f"fold{k}"; fd.mkdir(exist_ok=True)
        for nm, ps in (("train", tr), ("val", va)):
            (fd / f"{nm}.txt").write_text("\n".join((OUT / images[key]["file"]).as_posix() for key in sorted(images)
                                                    if key[0] in ps) + "\n", encoding="utf-8")
        (fd / "data.yaml").write_text(f"path: {fd.as_posix()}\ntrain: train.txt\nval: val.txt\nnc: 1\nnames: ['tooth']\n",
                                      encoding="utf-8")
        for nm, ps in (("train", tr), ("val", va), ("test", te)):
            imgs, anns = [], []
            for key in sorted(images):
                if key[0] not in ps:
                    continue
                v = images[key]; iid = len(imgs)
                imgs.append({"id": iid, "file_name": v["file"], "width": v["w"], "height": v["h"]})
                for fdi, (x1, y1, x2, y2) in v["boxes"].items():
                    anns.append({"id": len(anns), "image_id": iid, "category_id": FDI_TO_IDX[fdi],
                                 "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            (OUT / "coco" / f"fold{k}_{nm}.json").write_text(json.dumps(
                {"images": imgs, "annotations": anns,
                 "categories": [{"id": i, "name": str(n)} for i, n in enumerate(FDI32)]}), encoding="utf-8")
        print(f"fold {k}: train {len(tr)} / val {len(va)} / test {len(te)} patients")
    print("done:", OUT)


if __name__ == "__main__":
    main()
