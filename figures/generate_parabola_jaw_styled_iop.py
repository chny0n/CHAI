"""
Jaw-classification figure in the style of the Fig. 1 "Jaw Classification" panel (2026-12-02, user request):
tight crop around the arch, thin blue least-squares parabola y = a x^2 + b x + c through the centroids of the
YOLOv8n-seg predicted masks (yellow dots with a dark rim), a thin horizontal line through the mean centroid
with a small dot at it, and a black label box with green bold text "UPPER (a = ...)" / "LOWER (a = ...)" at
the bottom left. a is computed in original image pixels; upper if a > 0 (image y grows downward).
Sibling of generate_parabola_jaw_iop.py (not edited). Output OUTSIDE the public repo (IOP-Compass photos):
  C:/Users/chnyon/Desktop/figures_iop/parabola_jaw_styled_{patient}.png   (a) upper | (b) lower
  + parabola_jaw_styled_{patient}_{jaw}.png single panels
Usage: .venv/Scripts/python.exe figures/generate_parabola_jaw_styled_iop.py --patient Patient_242 --fold 4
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
BLUE, YELLOW, RIM, LABEL_BG, LABEL_FG = (40, 150, 235), (255, 225, 30), (40, 40, 40), (0, 0, 0), (70, 235, 100)


def font(size):
    for f in ("segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(img, c, width, margin=0.10):
    a, b, cc = np.polyfit(c[:, 0], c[:, 1], 2)
    x1, y1 = c.min(0); x2, y2 = c.max(0)
    mx, my = margin * (x2 - x1) + 60, margin * (y2 - y1) + 80
    upper = np.polyfit(c[:, 0], c[:, 1], 2)[0] > 0
    # extra room where the label goes: above the incisors for the upper jaw, below them for the lower jaw
    box = [int(max(0, x1 - mx)), int(max(0, y1 - (1.0 if upper else 1.0) * my)), int(min(img.width, x2 + mx)),
           int(min(img.height, y2 + (2.2 if upper else 3.4) * my))]
    # some IOP-Compass photos carry a white padding band/wedge at their border: trim rows/columns of the crop
    # that are partly white (but never cut into the centroids)
    arr = np.asarray(img.crop(box).convert("L"), float)
    white = arr > 245
    while box[3] - box[1] > 10 and white[box[3] - box[1] - 1 - (0)].mean() > 0.02 and box[3] > y2 + 20:
        box[3] -= 4; white = white[:box[3] - box[1]]
    while box[3] - box[1] > 10 and white[0].mean() > 0.02 and box[1] < y1 - 20:
        box[1] += 4; white = white[4:]
    while white[:, -1].mean() > 0.02 and box[2] > x2 + 20:
        box[2] -= 4; white = white[:, :-4]
    while white[:, 0].mean() > 0.02 and box[0] < x1 - 20:
        box[0] += 4; white = white[:, 4:]
    box = tuple(box)
    s = width / (box[2] - box[0])
    im = img.crop(box).resize((width, int((box[3] - box[1]) * s)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lw = max(2, width // 220)
    # horizontal reference line through the mean centroid, with a small dot at the mean
    cy = (c[:, 1].mean() - box[1]) * s; cx = (c[:, 0].mean() - box[0]) * s
    d.line([(0, cy), (im.width, cy)], fill=BLUE, width=max(1, lw // 2))
    r0 = max(3, width // 150)
    d.ellipse((cx - r0, cy - r0, cx + r0, cy + r0), fill=BLUE)
    # parabola
    xs = np.linspace(box[0], box[2], 400); ys = a * xs ** 2 + b * xs + cc
    pts = [((x - box[0]) * s, (y - box[1]) * s) for x, y in zip(xs, ys) if box[1] <= y <= box[3]]
    d.line(pts, fill=BLUE, width=lw)
    # centroids
    r = max(5, width // 70)
    for x, y in c:
        px, py = (x - box[0]) * s, (y - box[1]) * s
        d.ellipse((px - r, py - r, px + r, py + r), fill=YELLOW, outline=RIM, width=max(1, r // 4))
    # label
    jaw = "UPPER" if a > 0 else "LOWER"
    txt = f"{jaw}  (a = {a:.2e})".replace("e-0", "e-").replace("e+0", "e")
    # the label strip is added in main() after both photos have the same height, so both labels share one size
    return im, a, txt


def add_strip(im, txt, size):
    """black strip under the photo with the green label, one font size for every panel"""
    fn = font(size)
    d = ImageDraw.Draw(im)
    bb = d.textbbox((0, 0), "UPPERLOWER (a = -0.00e-0)", font=fn); h_ = bb[3] - bb[1]; pad = max(6, size // 4)
    out = Image.new("RGB", (im.width, im.height + h_ + 2 * pad), LABEL_BG)
    out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    tb = d.textbbox((0, 0), txt, font=fn)
    d.text((pad - tb[0], im.height + pad - bb[1]), txt, fill=LABEL_FG, font=fn)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="Patient_242")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--width", type=int, default=900)
    args = ap.parse_args()
    seg = pickle.load(open(RES / f"yolo_seg_preds_fold{args.fold}.pkl", "rb"))
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    panels = []
    for jaw in ("upper", "lower"):
        key = f"{args.patient}|{jaw}"
        p = seg[key]
        img = Image.open(DET / gt[key]["file"]).convert("RGB")
        c = np.array([np.asarray(q).mean(0) if len(q) else [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                      for q, b in zip(p["polys"], p["boxes"])], float)
        im, a, txt = panel(img, c, args.width)
        assert ("upper" if a > 0 else "lower") == jaw, "misclassified example - pick another patient"
        print(f"{jaw}: {len(c)} centroids, a = {a:.3e}")
        panels.append((im, txt, jaw))
    # both photos at the same height, then the label strips with ONE font size
    Hp = min(im.height for im, _, _ in panels)
    size = max(24, int(Hp * 0.075))
    out_p = []
    for im, txt, jaw in panels:
        im = add_strip(im.resize((int(im.width * Hp / im.height), Hp), Image.LANCZOS), txt, size)
        im.save(OUT / f"parabola_jaw_styled_{args.patient}_{jaw}.png", dpi=(300, 300))
        out_p.append(im)
    panels = out_p
    H = panels[0].height
    # final figure as composed by the user: "(a)" / "(b)" centered below
    sep = max(20, args.width // 45)
    fl = ImageFont.truetype("arial.ttf", max(28, args.width // 22)) if Path("C:/Windows/Fonts/arial.ttf").exists() else font(40)
    lb = ImageDraw.Draw(panels[0]).textbbox((0, 0), "(a)", font=fl); lh = lb[3] - lb[1]
    W = sum(im.width for im in panels) + sep
    fig = Image.new("RGB", (W, H + lh + 2 * sep), (255, 255, 255)); d = ImageDraw.Draw(fig); x = 0
    for tag, im in zip(("(a)", "(b)"), panels):
        fig.paste(im, (x, 0))
        bb = d.textbbox((0, 0), tag, font=fl)
        d.text((x + (im.width - (bb[2] - bb[0])) / 2 - bb[0], H + sep - bb[1]), tag, fill=(0, 0, 0), font=fl)
        x += im.width + sep
    out = OUT / f"parabola_jaw_styled_{args.patient}.png"
    fig.save(out, dpi=(600, 600)); print("saved", out, fig.size)


if __name__ == "__main__":
    main()
