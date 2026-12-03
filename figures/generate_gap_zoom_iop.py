"""
Zoomed, annotated version of the gap-term example for Fig. 3 (2026-12-02, user-provided design: bold panel
title, zoomed photo crop, number tag above each box, a gray explanation line and a colored conclusion line
under the photo). Main model: relpos probabilities + pair-gap term (w = 0.5), GT tooth boxes, test fold.
Sibling of generate_gap_example_iop.py (reuses its decoding; not edited).

Panels (zoom on the teeth around the missing position):
  (a) independent argmax          duplicated number in red
  (b) ordered assignment          teeth beyond the gap shifted by one, in red
  (c) pair model                  predicted empty position between the two teeth around the gap, orange
  (d) ordered + gap term          corrected teeth in green
Teeth that are correct and unchanged are drawn in gray. Every number in the text comes from the data.
Output OUTSIDE the public repo: C:/Users/chnyon/Desktop/figures_iop/gap_zoom_{patient}_{jaw}[_{a..d}].png
Usage: .venv/Scripts/python.exe figures/generate_gap_zoom_iop.py --fold 4 --patient Patient_242 --jaw lower
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "iop")); sys.path.insert(0, str(ROOT / "figures"))
import generate_gap_example_iop as G  # noqa: E402
import train_iop_kfold as T  # noqa: E402
from evaluate_iop_kfold import decode  # noqa: E402
from gap_decoder_iop import train_gap_model, sort_arch  # noqa: E402

RED, GREEN, GRAY, ORANGE, BLACK, WHITE = (210, 40, 40), (30, 150, 60), (90, 95, 105), (235, 130, 0), (0, 0, 0), (255, 255, 255)
OUT = G.OUT


def font(size, bold=True):
    names = ("NotoSansKR-Bold.otf", "segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for f in names:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=4); ap.add_argument("--patient", default="Patient_242")
    ap.add_argument("--jaw", default="lower"); ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--row", action="store_true",
                    help="1 x 4 layout for a two-column figure*: tighter side crop, short panel titles and lines")
    a = ap.parse_args()
    rows = T.load_rows()
    tr, _, _ = T.split_fold(rows, a.fold); gm = train_gap_model(tr)[0]
    P, ids, arch = G.fold_arches(rows, a.fold); idx = arch[(a.patient, a.jaw)]
    p, meta, truth, Q, w0, wg = G.decode_arch(P, ids, idx, rows, a.jaw, gm)
    am = np.array([decode(a.jaw, c) for c in p.argmax(1)])
    order, _, _, _ = sort_arch(meta)
    # the predicted gap (g >= 1) and the teeth around it
    m = int(np.argmax(Q[:, 1:].sum(1)))
    ia, ib = order[m], order[m + 1]
    beyond = [order[j] for j in range(m + 1, len(order))]
    focus = [order[m - 1], ia] + beyond if m >= 1 else [ia] + beyond
    gt = json.loads((G.DET / "gt_index.json").read_text(encoding="utf-8"))[f"{a.patient}|{a.jaw}"]
    img = Image.open(G.DET / gt["file"]).convert("RGB")
    boxes = {i: gt["boxes"][str(int(truth[i]))] for i in range(len(truth))}
    fx1 = min(boxes[i][0] for i in focus); fy1 = min(boxes[i][1] for i in focus)
    fx2 = max(boxes[i][2] for i in focus); fy2 = max(boxes[i][3] for i in focus)
    mg = 0.10 * max(fx2 - fx1, fy2 - fy1)
    top = mg + 0.14 * (fy2 - fy1)  # room for the number tag above the top-most box
    mx_ = 0.03 * (fx2 - fx1) if a.row else mg  # 1 x 4: keep only the teeth horizontally
    crop = (int(max(0, fx1 - mx_)), int(max(0, fy1 - top)), int(min(img.width, fx2 + mx_)), int(min(img.height, fy2 + mg)))
    s = a.width / (crop[2] - crop[0]); H = int((crop[3] - crop[1]) * s)
    base = img.crop(crop).resize((a.width, H), Image.LANCZOS)

    def bx(i):
        b = boxes[i]
        return [(b[0] - crop[0]) * s, (b[1] - crop[1]) * s, (b[2] - crop[0]) * s, (b[3] - crop[1]) * s]

    ftag = font(max(36, a.width // 11)); lw = max(5, a.width // 130)

    def tag(d, b, txt, col):
        bb = d.textbbox((0, 0), txt, font=ftag); w_, h_ = bb[2] - bb[0], bb[3] - bb[1]; pad = max(4, a.width // 150)
        x0, y0 = b[0], b[1] - h_ - 2 * pad - lw
        if y0 < 0:  # no room above the box (tooth at the photo edge): put the tag inside its top-left corner
            x0, y0 = b[0] + lw, b[1] + lw
        d.rectangle((x0, y0, x0 + w_ + 2 * pad, y0 + h_ + 2 * pad), fill=WHITE)
        d.text((x0 + pad - bb[0], y0 + pad - bb[1]), txt, fill=col, font=ftag)

    def numbered(pred, focus_col):
        im = base.copy(); d = ImageDraw.Draw(im)
        for i in focus:
            col = focus_col(i, pred)
            b = bx(i); d.rectangle(b, outline=col, width=lw); tag(d, b, str(int(pred[i])), col)
        return im

    def col_err(i, pred):
        return GRAY if pred[i] == truth[i] else RED

    def col_fix(i, pred):
        return GREEN if w0[i] != truth[i] and pred[i] == truth[i] else (GRAY if pred[i] == truth[i] else RED)

    im_c = base.copy(); d = ImageDraw.Draw(im_c)
    for i in focus:
        d.rectangle(bx(i), outline=GRAY, width=lw)
    ca = ((bx(ia)[0] + bx(ia)[2]) / 2, (bx(ia)[1] + bx(ia)[3]) / 2); cb = ((bx(ib)[0] + bx(ib)[2]) / 2, (bx(ib)[1] + bx(ib)[3]) / 2)
    d.line([ca, cb], fill=ORANGE, width=lw * 2)
    g = int(Q[m].argmax()); gtxt = f"g = {'2+' if g == 2 else g}"
    bb = d.textbbox((0, 0), gtxt, font=ftag); mx, my = (ca[0] + cb[0]) / 2, (ca[1] + cb[1]) / 2; pad = max(4, a.width // 150)
    d.rectangle((mx + 10, my - (bb[3] - bb[1]) / 2 - pad, mx + 10 + bb[2] - bb[0] + 2 * pad, my + (bb[3] - bb[1]) / 2 + pad), fill=WHITE)
    d.text((mx + 10 + pad - bb[0], my - (bb[3] - bb[1]) / 2 - bb[1]), gtxt, fill=ORANGE, font=ftag)

    ta, tb = int(truth[ia]), int(truth[ib])
    shifted = [i for i in beyond if w0[i] != truth[i]]
    dup_teeth = [i for i in focus if am[i] != truth[i]]
    dupnum = int(am[dup_teeth[0]]) if dup_teeth else None
    holders = [i for i in focus if am[i] == dupnum]
    pr = lambda i, f: p[i, [decode(a.jaw, c) for c in range(16)].index(f)] * 100  # noqa: E731
    panels = [
        (f"(a) Independent argmax: FDI {dupnum} duplicated", numbered(am, col_err),
         "P(FDI {}): ".format(dupnum) + ", ".join(f"Tooth {int(truth[i])} = {pr(i, dupnum):.1f}%" for i in holders),
         f"\u2192 Both teeth map to FDI {dupnum}, impossible within one arch", RED),
        ("(b) Ordered assignment: Shifted by one position", numbered(w0, col_err),
         f"Duplicate removed, but no position is left empty after tooth {ta}",
         "\u2192 " + ", ".join(f"Tooth {int(truth[i])} = FDI {int(w0[i])}" for i in shifted), RED),
        ("(c) Pair model: One empty position predicted", im_c,
         f"Between teeth {ta} and {tb}: P(g = {g}) = {Q[m, g] * 100:.1f}%",
         f"\u2192 {g} position{'s' if g > 1 else ''} must be skipped between them", ORANGE),
        (f"(d) Ordered + gap term: Position {ta + 1} skipped", numbered(wg, col_fix),
         f"Tooth {ta}: Keeps FDI {ta} (unchanged)",
         "\u2192 " + ", ".join(f"Tooth {int(truth[i])} = FDI {int(wg[i])}" for i in shifted)
         + f" (P(FDI {int(truth[shifted[-1]])}) = {pr(shifted[-1], int(truth[shifted[-1]])):.1f}%)", GREEN),
    ]
    if a.row:  # short versions; the full explanation is in the caption and the text
        sh = shifted
        panels = [
            ("(a) Argmax", panels[0][1], f"P(FDI {dupnum}) = " + ", ".join(f"{pr(i, dupnum):.1f}%" for i in holders),
             f"→ FDI {dupnum} duplicated", RED),
            ("(b) Ordered assignment", panels[1][1], "Duplicate removed",
             "→ FDI " + ", ".join(str(int(w0[i])) for i in sh) + ": shifted by one", RED),
            ("(c) Pair model", panels[2][1], f"Teeth {ta}–{tb}: P(g = {g}) = {Q[m, g] * 100:.1f}%",
             f"→ Skip {g} position{'s' if g > 1 else ''}", ORANGE),
            ("(d) Ordered + gap term", panels[3][1], f"Tooth {ta} unchanged",
             "→ FDI " + ", ".join(str(int(wg[i])) for i in sh)
             + f" (P(FDI {int(truth[sh[-1]])}) = {pr(sh[-1], int(truth[sh[-1]])):.1f}%)", GREEN),
        ]
        fh = font(max(30, a.width // 13)); ft = font(max(26, a.width // 17))
    else:
        fh = font(max(22, a.width // 26)); ft = font(max(20, a.width // 30))
    gap_y = max(10, a.width // 60); out_panels = []
    for title, im, gray_line, col_line, col in panels:
        # fixed title height (same for every panel) so the photos line up
        tb_ = ImageDraw.Draw(im).textbbox((0, 0), "(Agdpq)", font=fh); lh = ImageDraw.Draw(im).textbbox((0, 0), "Ag", font=ft)
        th, l_h = tb_[3] - tb_[1], lh[3] - lh[1]
        Hp = th + gap_y + im.height + gap_y + 2 * l_h + 3 * gap_y
        pan = Image.new("RGB", (a.width, Hp), WHITE); d = ImageDraw.Draw(pan)
        d.text((0, -tb_[1]), title, fill=BLACK, font=fh)
        pan.paste(im, (0, th + gap_y))
        y = th + gap_y + im.height + gap_y
        d.text((0, y - lh[1]), gray_line, fill=GRAY, font=ft)
        d.text((0, y + l_h + gap_y - lh[1]), col_line, fill=col, font=ft)
        out_panels.append(pan)
    OUT.mkdir(exist_ok=True); stem = f"gap_zoom_{a.patient}_{a.jaw}" + ("_row" if a.row else "")
    for tag_, pan in zip("abcd", out_panels):
        pan.save(OUT / f"{stem}_{tag_}.png", dpi=(300, 300))
    sep = 3 * gap_y
    ph = max(pn.height for pn in out_panels)
    if a.row:  # 1 x 4
        fig = Image.new("RGB", (4 * a.width + 3 * sep, ph), WHITE)
        for n, pn in enumerate(out_panels):
            fig.paste(pn, (n * (a.width + sep), 0))
    else:  # 2 x 2 grid: (a) (b) / (c) (d)
        fig = Image.new("RGB", (2 * a.width + sep, 2 * ph + sep), WHITE)
        for n, pn in enumerate(out_panels):
            fig.paste(pn, ((n % 2) * (a.width + sep), (n // 2) * (ph + sep)))
    fig.save(OUT / f"{stem}.png", dpi=(300, 300))
    for t_, _, g_, c_, _ in panels:
        print(t_, "|", g_, "|", c_)
    print("saved", OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
