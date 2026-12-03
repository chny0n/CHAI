"""
Assignment figure for the IOP-Compass version (2026-11-29, main model archctx): one test-fold arch
(found by figures/find_ordered_fix_example_iop.py) numbered from the same archctx probabilities by
(a) independent argmax, (b) Hungarian assignment, (c) the anatomically ordered assignment.
Ground-truth tooth boxes; label = predicted FDI number, green if correct, red if wrong; a duplicated
number is underlined in the caption sense by a red box. Output goes OUTSIDE the public repo (the photo
is IOP-Compass data): C:/Users/chnyon/Desktop/figures_iop/ordered_fix_{patient}_{jaw}.png
Usage: .venv/Scripts/python.exe figures/generate_ordered_fix_example_iop.py --fold 3 --patient Patient_660 --jaw upper
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "iop"))
from train_iop_kfold import load_rows  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402

RES = ROOT / "iop" / "results"
DET = ROOT / "iop" / "det_data"
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")
GREEN, RED, WHITE = (0, 170, 60), (220, 30, 30), (255, 255, 255)


def font(size):
    for f in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--jaw", required=True)
    ap.add_argument("--width", type=int, default=900, help="width of each panel in pixels")
    args = ap.parse_args()
    rows = load_rows()
    P = np.load(RES / f"probs_archctx_fold{args.fold}.npy"); ids = json.loads((RES / f"rows_archctx_fold{args.fold}.json").read_text())
    idx = [i for i, rid in enumerate(ids) if rows[rid]["patient_id"] == args.patient and rows[rid]["jaw"] == args.jaw]
    assert idx, "arch not in this test fold"
    p = P[idx]; jaw = args.jaw
    meta = np.array([[float(rows[ids[i]][c]) for c in ("x1", "y1", "x2", "y2")] for i in idx])
    truth = [int(rows[ids[i]]["fdi_number"]) for i in idx]
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))[f"{args.patient}|{jaw}"]
    img = Image.open(DET / gt["file"]).convert("RGB")
    boxes = [gt["boxes"][str(t)] for t in truth]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes); x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    m = 0.06 * max(x2 - x1, y2 - y1)
    crop = (int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(img.width, x2 + m)), int(min(img.height, y2 + m)))
    s = args.width / (crop[2] - crop[0])
    panels = []
    for tag, cls in (("(a) Argmax", p.argmax(1)), ("(b) Hungarian", hungarian(p)), ("(c) Ordered", ordered(p, meta, jaw))):
        pred = [decode(jaw, c) for c in cls]
        dup = {f for f, n in Counter(pred).items() if n > 1}
        im = img.crop(crop).resize((args.width, int((crop[3] - crop[1]) * s)), Image.LANCZOS)
        d = ImageDraw.Draw(im); fn = font(max(18, args.width // 30))
        for b, t, f in zip(boxes, truth, pred):
            bx = [(b[0] - crop[0]) * s, (b[1] - crop[1]) * s, (b[2] - crop[0]) * s, (b[3] - crop[1]) * s]
            col = GREEN if f == t else RED
            d.rectangle(bx, outline=col, width=4 if f in dup else 2)
            txt = str(f); bb = d.textbbox((0, 0), txt, font=fn); w, h = bb[2] - bb[0], bb[3] - bb[1]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            d.rectangle((cx - w / 2 - 5, cy - h / 2 - 5, cx + w / 2 + 5, cy + h / 2 + 5), fill=WHITE, outline=col, width=2)
            d.text((cx - w / 2 - bb[0], cy - h / 2 - bb[1]), txt, fill=col, font=fn)
        n_ok = sum(f == t for f, t in zip(pred, truth))
        print(f"{tag}: {n_ok}/{len(truth)} correct, duplicated {sorted(dup)}; "
              + ", ".join(f"{t}->{f}" for t, f in zip(truth, pred) if f != t))
        panels.append((tag, im))
    hdr = max(30, args.width // 18)
    W = sum(im.width for _, im in panels) + 20 * (len(panels) - 1); H = max(im.height for _, im in panels) + hdr
    fig = Image.new("RGB", (W, H), WHITE); d = ImageDraw.Draw(fig); fh = font(int(hdr * 0.7)); x = 0
    for tag, im in panels:
        fig.paste(im, (x, hdr)); bb = d.textbbox((0, 0), tag, font=fh)
        d.text((x + (im.width - (bb[2] - bb[0])) / 2, (hdr - (bb[3] - bb[1])) / 2 - bb[1]), tag, fill=(0, 0, 0), font=fh)
        x += im.width + 20
    OUT.mkdir(exist_ok=True)
    out = OUT / f"ordered_fix_{args.patient}_{jaw}.png"
    fig.save(out, dpi=(300, 300)); print("saved", out)
    for t, i in zip(truth, idx):
        top = np.argsort(-P[i])[:2]
        print(f"  GT {t}: top-2 {decode(jaw, top[0])} {P[i, top[0]] * 100:.1f}% / {decode(jaw, top[1])} {P[i, top[1]] * 100:.1f}%")


if __name__ == "__main__":
    main()
