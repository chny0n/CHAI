"""
Figure 3 panels for the GroupKFold version of the paper (2026-11-26): the Hungarian-fix example
lower_792.png (GroupKFold held-out test set; found by ResNet/find_hungarian_fix_example_groupkfold.py),
using the fold-0 model's saved raw softmax (ResNet/results_cv/probs_proposed_fold0.npy).

Same drawing style as generate_class12_arch.py / generate_example_crop.py (which stay untouched and
still refer to the old fixed-split example lower_42019.png). Writes, in the project root:
  results_class12_arch_792_cv_before.png  full arch, RAW argmax class12 badges (duplicated class = red)
  results_class12_arch_792_cv_after.png   full arch, Hungarian class12 badges
  results_example_crop_792_cv_before.png  tight crop around FDI31/FDI32, RAW decoded FDI (green ok / red wrong)
  results_example_crop_792_cv_after.png   same crop after Hungarian assignment
and prints the per-tooth probabilities shown in the text. Torch-free.

Usage:
    .venv/Scripts/python.exe figures/generate_hungarian_fix_example_cv.py [--fold 0]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FIG_DIR = Path(__file__).resolve().parent
ROOT = FIG_DIR.parent
sys.path.append(str(FIG_DIR))
sys.path.append(str(ROOT / "ResNet"))
from generate_example_crop import draw_badge, get_font, GREEN, RED, MARGIN, FONT_SIZE as CROP_FONT  # noqa: E402
from generate_class12_arch import GRAY, FONT_SIZE as ARCH_FONT  # noqa: E402
from postprocess import resolve_arch_chai  # noqa: E402

DATASET_DIR = ROOT.parent / "dataset"
CSV_PATH = ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
JAW, IMAGE_NAME, FDI_LIST = "lower", "lower_792.png", [31, 32]
JAW_TENS = {"lower": (3, 4), "upper": (1, 2)}


def load_gt_boxes(split, jaw, image_name):
    with open(DATASET_DIR / split / "labels_json" / jaw / f"{Path(image_name).stem}.json", encoding="utf-8") as f:
        data = json.load(f)
    boxes = {}
    for t in data.get("tooth", []):
        seg = t.get("segmentation", [])
        if t.get("teeth_num") is None or not seg:
            continue
        xs, ys = [p[0] for p in seg], [p[1] for p in seg]
        boxes[t["teeth_num"]] = (min(xs), min(ys), max(xs), max(ys))
    return boxes


def decode(c):
    return JAW_TENS[JAW][int(c) // 6] * 10 + int(c) % 6 + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    off, rows = 0, None
    seen = {}
    with open(CSV_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cv_role"] == "test":
                seen.setdefault((r["jaw"], r["image_name"]), []).append(r)
    for key, rr in seen.items():
        if key == (JAW, IMAGE_NAME):
            rows = rr
            break
        off += len(rr)
    assert rows is not None, "example not in the GroupKFold test set"
    probs = np.load(ROOT / "ResNet" / "results_cv" / f"probs_proposed_fold{args.fold}.npy")[off:off + len(rows)]
    raw, hung = probs.argmax(1), resolve_arch_chai(probs)
    truth = [int(r["fdi_number"]) for r in rows]
    split = rows[0]["orig_split"]
    boxes = load_gt_boxes(split, JAW, IMAGE_NAME)
    img = Image.open(DATASET_DIR / split / "images" / JAW / IMAGE_NAME).convert("RGB")

    for i, t in enumerate(truth):
        print(f"FDI{t}: raw class {raw[i]} -> FDI{decode(raw[i])} ({probs[i, raw[i]] * 100:.1f}%) | "
              f"Hungarian class {hung[i]} -> FDI{decode(hung[i])} ({probs[i, hung[i]] * 100:.1f}%)")

    for tag, pred in (("before", raw), ("after", hung)):
        # full arch, class12 badges
        base = img.copy(); draw = ImageDraw.Draw(base)
        fn, fp = get_font(ARCH_FONT), get_font(round(ARCH_FONT * 0.4))
        dup = {c for c, n in Counter(pred.tolist()).items() if n > 1}
        for i, t in enumerate(truth):
            x1, y1, x2, y2 = boxes[t]
            draw_badge(draw, (x1 + x2) / 2, (y1 + y2) / 2, str(int(pred[i])), RED if pred[i] in dup else GRAY, fn, fp)
        out = ROOT / f"results_class12_arch_792_cv_{tag}.png"
        base.save(out, dpi=(200, 200)); print("saved", out)

        # tight crop, decoded FDI badges
        base = img.copy(); draw = ImageDraw.Draw(base)
        fn, fp = get_font(CROP_FONT), get_font(round(CROP_FONT * 0.4))
        xs1, ys1, xs2, ys2 = [], [], [], []
        for i, t in enumerate(truth):
            if t not in FDI_LIST:
                continue
            x1, y1, x2, y2 = boxes[t]
            xs1.append(x1); ys1.append(y1); xs2.append(x2); ys2.append(y2)
            p = decode(pred[i]); color = GREEN if p == t else RED
            draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
            draw_badge(draw, (x1 + x2) / 2, (y1 + y2) / 2, str(p), color, fn, fp)
        l, r_, tp, b = MARGIN
        crop = base.crop((max(0, int(min(xs1) - l)), max(0, int(min(ys1) - tp)),
                          min(base.width, int(max(xs2) + r_)), min(base.height, int(max(ys2) + b))))
        out = ROOT / f"results_example_crop_792_cv_{tag}.png"
        crop.save(out, dpi=(200, 200)); print("saved", out)

        # Figure-3 style (matches the old comp3 panel): wide crop around FDI31/FDI32, thick boxes and a
        # small white label with the class12 number above each box's top-left corner.
        # before: both colliding teeth red; after: both green (correctly assigned).
        base = img.copy(); draw = ImageDraw.Draw(base)
        color = RED if tag == "before" else GREEN
        lab_font = get_font(44)
        sel = [(i, t) for i, t in enumerate(truth) if t in FDI_LIST]
        for i, t in sel:
            x1, y1, x2, y2 = boxes[t]
            # after: the tooth that keeps class 0 (unchanged) is gray, the reassigned one green
            color = RED if tag == "before" else (GRAY if int(pred[i]) == 0 else GREEN)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=5)
            txt = str(int(pred[i]))
            bb = draw.textbbox((0, 0), txt, font=lab_font)
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            pad = 6
            lx1, ly2 = x1, y1 - 4
            draw.rectangle((lx1, ly2 - h - 2 * pad, lx1 + w + 2 * pad, ly2), fill=(255, 255, 255))
            draw.text((lx1 + pad - bb[0], ly2 - h - pad - bb[1]), txt, fill=color, font=lab_font)
        bx1 = min(boxes[t][0] for _, t in sel); bx2 = max(boxes[t][2] for _, t in sel)
        by1 = min(boxes[t][1] for _, t in sel); by2 = max(boxes[t][3] for _, t in sel)
        span = bx2 - bx1
        crop = base.crop((max(0, int(bx1 - 0.9 * span)), max(0, int(by1 - 0.45 * (by2 - by1) - 60)),
                          min(base.width, int(bx2 + 0.9 * span)), min(base.height, int(by2 + 0.25 * (by2 - by1)))))
        out = ROOT / f"results_collision_crop_792_cv_{tag}.png"
        crop.save(out, dpi=(200, 200)); print("saved", out)


if __name__ == "__main__":
    main()
