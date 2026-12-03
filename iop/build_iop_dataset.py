"""
IOP-Compass (clinical, real-patient) dataset preparation for the CHAI numbering model (2026-11-26).

Input:  ../dataset/IOP_compass/Patient_{n}/IOP_{Upper,Down}_{n}.{png,json}
        (occlusal views only; JSON: patient_id, teeth[{FDI_NUM, x_min, y_min, x_max, y_max, contour, arch}])
Output: iop/csv/features_iop.csv   one row per tooth
        iop/cropped_tooth/Patient_{n}/{upper,lower}_{fdi}.jpg   precropped teeth (pad 10, int box)
        iop/csv/iop_folds.json      patient -> fold, plus fold summary

Conventions follow the AIHub CHAI pipeline exactly, extended from digits 1-6 to 1-8:
  - crop: int()-truncated contour bounding box with pad=10 (evaluate_chai.py convention)
  - meta vector: functions/features/coords_chai.get_normalized_coords_chai (box / image size,
    Y-flip for the lower jaw)
  - class16 = local_quadrant * 8 + (digit - 1), local_quadrant 0 = tens 1 (upper) / 3 (lower),
    1 = tens 2 (upper) / 4 (lower)  [same local-quadrant order as class12's JAW_TENS]
Folds: 5-fold StratifiedGroupKFold over PATIENTS (upper + lower arch of a patient always in the same
fold), stratified by the patient's hardest missing pattern among digits 1-6
(0 none, 1 symmetric missing, 2 asymmetric missing), shuffle with random_state=0.

Usage:
    .venv/Scripts/python.exe iop/build_iop_dataset.py [--skip_crops]
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.append(str(ROOT / "functions" / "features"))
from coords_chai import get_normalized_coords_chai  # noqa: E402

sys.path.insert(0, str(IOP_DIR))
from data_paths import IOP_COMPASS as DATA, IMAGE_BASE  # noqa: E402
CSV_DIR = IOP_DIR / "csv"
CROP_DIR = IOP_DIR / "cropped_tooth"
VIEWS = {"Upper": "upper", "Down": "lower"}
JAW_TENS = {"upper": (1, 2), "lower": (3, 4)}
N_FOLDS, SEED, PAD = 5, 0, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_crops", action="store_true")
    args = ap.parse_args()
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    rows, arch_pattern = [], {}
    pdirs = sorted(glob.glob(str(DATA / "Patient_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    for i, pdir in enumerate(pdirs):
        pid = Path(pdir).name
        for view, jaw in VIEWS.items():
            js = glob.glob(os.path.join(pdir, f"IOP_{view}_*.json"))
            if not js:
                continue
            img_path = js[0][:-5] + ".png"
            with open(js[0], encoding="utf-8") as f:
                d = json.load(f)
            img = Image.open(img_path)
            w, h = img.size
            if not args.skip_crops:
                img = img.convert("RGB")
                (CROP_DIR / pid).mkdir(parents=True, exist_ok=True)
            tens_local = {JAW_TENS[jaw][0]: 0, JAW_TENS[jaw][1]: 1}
            present = set()
            for t in d["teeth"]:
                fdi = int(t["FDI_NUM"])
                tens, digit = fdi // 10, fdi % 10
                if tens not in tens_local or not 1 <= digit <= 8:
                    raise SystemExit(f"{pid} {view}: unexpected FDI {fdi}")
                present.add(fdi)
                poly = t["contour"]
                x1, y1, x2, y2 = get_normalized_coords_chai(poly, (w, h), jaw)
                xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                box = (int(max(0, min(xs) - PAD)), int(max(0, min(ys) - PAD)),
                       int(min(w, max(xs) + PAD)), int(min(h, max(ys) + PAD)))
                crop_rel = f"{pid}/{jaw}_{fdi}.jpg"
                if not args.skip_crops:
                    img.crop(box).save(CROP_DIR / crop_rel, quality=95)
                rows.append({"patient_id": pid, "jaw": jaw, "image_path": os.path.relpath(img_path, IMAGE_BASE),
                             "img_w": w, "img_h": h, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "fdi_number": fdi, "fdi_tens": tens, "fdi_digit": digit,
                             "class16": tens_local[tens] * 8 + digit - 1, "crop": crop_rel})
            ma = frozenset(x for x in range(1, 7) if JAW_TENS[jaw][0] * 10 + x not in present)
            mb = frozenset(x for x in range(1, 7) if JAW_TENS[jaw][1] * 10 + x not in present)
            arch_pattern[(pid, jaw)] = 0 if not (ma or mb) else (1 if ma == mb else 2)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pdirs)} patients", flush=True)

    # patient-level stratified group 5-fold
    patients = sorted({r["patient_id"] for r in rows}, key=lambda p: int(p.rsplit("_", 1)[1]))
    strat = np.array([max(v for (p, _), v in arch_pattern.items() if p == pid) for pid in patients])
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_of = {}
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(patients)), strat, groups=patients)):
        for j in te:
            fold_of[patients[j]] = k
    for r in rows:
        r["fold"] = fold_of[r["patient_id"]]

    with open(CSV_DIR / "features_iop.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for k in range(N_FOLDS):
        ps = [p for p in patients if fold_of[p] == k]
        arches = [(p, j) for (p, j) in arch_pattern if fold_of[p] == k]
        summary[k] = {"patients": len(ps), "arches": len(arches), "teeth": sum(r["fold"] == k for r in rows),
                      "arch_missing_sym": sum(arch_pattern[a] == 1 for a in arches),
                      "arch_missing_asym": sum(arch_pattern[a] == 2 for a in arches)}
        print(f"fold {k}: {summary[k]}")
    (CSV_DIR / "iop_folds.json").write_text(json.dumps({"seed": SEED, "fold_of_patient": fold_of, "summary": summary},
                                                       indent=1), encoding="utf-8")
    print(f"rows {len(rows)} | patients {len(patients)} | arches {len(arch_pattern)} | saved {CSV_DIR}")


if __name__ == "__main__":
    main()
