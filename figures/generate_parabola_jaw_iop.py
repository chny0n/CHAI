"""
Jaw-classification figure for the IOP-Compass version (2026-11-29): an upper and a lower occlusal photo
of one fold-0 test patient, the centroids of the YOLOv8-seg predicted masks (yellow dots,
iop/results/yolo_seg_preds_fold0.pkl) and the least-squares parabola y = a x^2 + b x + c through them;
upper if a > 0 (image y grows downward). Output goes OUTSIDE the public repo (IOP-Compass photos):
C:/Users/chnyon/Desktop/figures_iop/parabola_jaw_iop.png
Usage: .venv/Scripts/python.exe figures/generate_parabola_jaw_iop.py [--patient Patient_1]
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "iop" / "results"
DET = ROOT / "iop" / "det_data"
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def font(size):
    for f in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="Patient_1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--width", type=int, default=1000)
    args = ap.parse_args()
    seg = pickle.load(open(RES / f"yolo_seg_preds_fold{args.fold}.pkl", "rb"))
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    panels = []
    for tag, jaw in (("(a)", "upper"), ("(b)", "lower")):
        key = f"{args.patient}|{jaw}"
        p = seg[key]
        img = Image.open(DET / gt[key]["file"]).convert("RGB")
        c = np.array([np.asarray(q).mean(0) if len(q) else [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                      for q, b in zip(p["polys"], p["boxes"])], float)
        a, b, cc = np.polyfit(c[:, 0], c[:, 1], 2)
        pred = "upper" if a > 0 else "lower"
        s = args.width / img.width
        im = img.resize((args.width, int(img.height * s)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        xs = np.linspace(c[:, 0].min() - 0.05 * img.width, c[:, 0].max() + 0.05 * img.width, 200)
        ys = a * xs ** 2 + b * xs + cc
        pts = [(x * s, y * s) for x, y in zip(xs, ys) if 0 <= y < img.height]
        d.line(pts, fill=(0, 200, 255), width=max(3, args.width // 250))
        r = max(5, args.width // 120)
        for x, y in c * s:
            d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 220, 0), outline=(0, 0, 0))
        fn = font(args.width // 22)
        txt = f"{tag} a = {a:.2e} > 0: upper" if a > 0 else f"{tag} a = {a:.2e} \u2264 0: lower"
        bb = d.textbbox((0, 0), txt, font=fn)
        d.rectangle((10, 10, 30 + bb[2] - bb[0], 30 + bb[3] - bb[1]), fill=(255, 255, 255))
        d.text((20 - bb[0], 20 - bb[1]), txt, fill=(0, 0, 0), font=fn)
        print(f"{jaw}: {len(c)} centroids, a = {a:.3e} -> {pred}")
        assert pred == jaw, "misclassified example - pick another patient"
        panels.append(im)
    W = sum(im.width for im in panels) + 20; H = max(im.height for im in panels)
    fig = Image.new("RGB", (W, H), (255, 255, 255)); x = 0
    for im in panels:
        fig.paste(im, (x, 0)); x += im.width + 20
    OUT.mkdir(exist_ok=True)
    out = OUT / "parabola_jaw_iop.png"
    fig.save(out, dpi=(300, 300)); print("saved", out)


if __name__ == "__main__":
    main()
