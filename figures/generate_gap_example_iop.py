"""
Gap-term example for the revised Fig. 1 (iii) / Fig. 3 (2026-12-02, main model relpos + pair-gap term, w = 0.5).
Sibling of generate_ordered_fix_example_iop.py (not edited).

  find  : list test-fold arches with missing teeth (1-6) where the ordered assignment WITHOUT the gap term
          is wrong and WITH the gap term (w = 0.5) every tooth is correct (relpos GT-crop probabilities,
          pair model fit on the fold's training patients, as in iop/gtcrop_records_valw_iop.py)
  draw  : three panels for one arch, ground-truth tooth boxes:
          (a) ordered assignment without the gap term   (green = correct, red = wrong)
          (b) pair model: predicted number of empty positions between consecutive teeth along the arch
              (line between centers; label "g" and its probability; pairs with g >= 1 in orange)
          (c) ordered assignment with the gap term
          + a JSON with every number used (sort order, top-2 class probabilities, gap probabilities)
Output goes OUTSIDE the public repo (IOP-Compass photo): C:/Users/chnyon/Desktop/figures_iop/
Usage:  .venv/Scripts/python.exe figures/generate_gap_example_iop.py find [--top 15]
        .venv/Scripts/python.exe figures/generate_gap_example_iop.py draw --fold K --patient Patient_X --jaw upper
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "iop"))
import train_iop_kfold as T  # noqa: E402
from evaluate_iop_kfold import decode  # noqa: E402
from decoder_variants_iop import ordered, SLOT_ORDER  # noqa: E402
from gap_decoder_iop import pair_features, gap_ordered, train_gap_model, sort_arch  # noqa: E402

RES = ROOT / "iop" / "results"
DET = ROOT / "iop" / "det_data"
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")
W_MAIN = 0.5
GREEN, RED, ORANGE, GRAY, WHITE = (0, 170, 60), (220, 30, 30), (240, 140, 0), (150, 150, 150), (255, 255, 255)


def font(size):
    for f in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fold_arches(rows, k):
    P = np.load(RES / f"probs_relpos_fold{k}.npy"); ids = json.loads((RES / f"rows_relpos_fold{k}.json").read_text())
    arch = defaultdict(list)
    for i, rid in enumerate(ids):
        arch[(rows[rid]["patient_id"], rows[rid]["jaw"])].append(i)
    return P, ids, arch


def decode_arch(P, ids, idx, rows, jaw, gm):
    p = P[idx]
    meta = np.array([[float(rows[ids[i]][c]) for c in ("x1", "y1", "x2", "y2")] for i in idx])
    truth = np.array([int(rows[ids[i]]["fdi_number"]) for i in idx])
    _, Fp = pair_features(meta, jaw)
    Q = np.clip(gm.predict_proba(Fp), 1e-6, 1)
    w0 = np.array([decode(jaw, c) for c in ordered(p, meta, jaw)])
    wg = np.array([decode(jaw, c) for c in gap_ordered(p, meta, jaw, np.log(Q), W_MAIN)])
    return p, meta, truth, Q, w0, wg


def missing_teeth(truth):
    fd = set(int(t) for t in truth)
    return sorted(q * 10 + d for q in {f // 10 for f in fd} for d in range(1, 7) if q * 10 + d not in fd)


def find(top):
    rows = T.load_rows(); cands = []
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k); gm = train_gap_model(tr)[0]
        P, ids, arch = fold_arches(rows, k)
        for (pid, jaw), idx in arch.items():
            if len(idx) < 8:
                continue
            p, meta, truth, Q, w0, wg = decode_arch(P, ids, idx, rows, jaw, gm)
            miss = missing_teeth(truth)
            if miss and (wg == truth).all() and (w0 != truth).any():
                order, _, _, _ = sort_arch(meta)
                slot = [SLOT_ORDER[jaw].index(int(rows[ids[idx[i]]]["class16"])) for i in order]
                tg = [min(b - a - 1, 2) for a, b in zip(slot, slot[1:])]
                pg = Q.argmax(1).tolist()
                real = [m for m, g in enumerate(tg) if g >= 1]
                hit = bool(real) and all(pg[m] == tg[m] for m in real)  # every real gap predicted with the right size
                false_gap = sum(1 for m, g in enumerate(pg) if g >= 1 and tg[m] == 0)
                cands.append((int((w0 != truth).sum()), k, pid, jaw, len(idx), miss, hit, false_gap))
    cands.sort(key=lambda c: (not c[6], c[7], -c[0], len(c[5]), -c[4]))
    print(f"{len(cands)} arches: wrong without the gap term, fully correct with it (missing teeth among 1-6)")
    for c in cands[:top]:
        print(f"  real gaps predicted {'YES' if c[6] else 'no '} false gaps {c[7]} | errors w/o gap {c[0]:2d} | "
              f"fold {c[1]} {c[2]} {c[3]:5s} | {c[4]} teeth | missing {c[5]}")


def draw(k, patient, jaw, width, four=False):
    rows = T.load_rows()
    tr, _, _ = T.split_fold(rows, k); gm = train_gap_model(tr)[0]
    P, ids, arch = fold_arches(rows, k)
    idx = arch[(patient, jaw)]
    assert idx, "arch not in this test fold"
    p, meta, truth, Q, w0, wg = decode_arch(P, ids, idx, rows, jaw, gm)
    order, _, _, _ = sort_arch(meta)
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))[f"{patient}|{jaw}"]
    img = Image.open(DET / gt["file"]).convert("RGB")
    boxes = [gt["boxes"][str(t)] for t in truth]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes); x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    mg = 0.06 * max(x2 - x1, y2 - y1)
    crop = (int(max(0, x1 - mg)), int(max(0, y1 - mg)), int(min(img.width, x2 + mg)), int(min(img.height, y2 + mg)))
    s = width / (crop[2] - crop[0]); H = int((crop[3] - crop[1]) * s)
    bx = [[(b[0] - crop[0]) * s, (b[1] - crop[1]) * s, (b[2] - crop[0]) * s, (b[3] - crop[1]) * s] for b in boxes]
    ctr = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in bx]
    fn = font(max(18, width // 30)); fs = font(max(14, width // 42))

    def labels(pred):
        im = img.crop(crop).resize((width, H), Image.LANCZOS); d = ImageDraw.Draw(im)
        dup = {int(f) for f in pred if list(pred).count(f) > 1}
        for b, (cx, cy), t, f in zip(bx, ctr, truth, pred):
            col = GREEN if f == t else RED
            d.rectangle(b, outline=col, width=8 if int(f) in dup else 3)  # thick box = duplicated number
            txt = str(f); bb = d.textbbox((0, 0), txt, font=fn); w_, h_ = bb[2] - bb[0], bb[3] - bb[1]
            d.rectangle((cx - w_ / 2 - 5, cy - h_ / 2 - 5, cx + w_ / 2 + 5, cy + h_ / 2 + 5), fill=WHITE, outline=col, width=2)
            d.text((cx - w_ / 2 - bb[0], cy - h_ / 2 - bb[1]), txt, fill=col, font=fn)
        return im

    im_b = img.crop(crop).resize((width, H), Image.LANCZOS); d = ImageDraw.Draw(im_b)
    for b in bx:
        d.rectangle(b, outline=GRAY, width=2)
    gaps = []
    for m in range(len(order) - 1):
        a, c = order[m], order[m + 1]; g = int(Q[m].argmax())
        col = ORANGE if g >= 1 else GRAY
        d.line([ctr[a], ctr[c]], fill=col, width=5 if g >= 1 else 2)
        mx, my = (ctr[a][0] + ctr[c][0]) / 2, (ctr[a][1] + ctr[c][1]) / 2
        txt = f"g={'2+' if g == 2 else g} {Q[m, g] * 100:.0f}%"
        if g >= 1:
            bb = d.textbbox((0, 0), txt, font=fs)
            d.rectangle((mx - 4, my - 4, mx + bb[2] - bb[0] + 8, my + bb[3] - bb[1] + 8), fill=WHITE, outline=col, width=2)
            d.text((mx + 2 - bb[0], my + 2 - bb[1]), txt, fill=col, font=fs)
        gaps.append({"pair": [int(truth[a]), int(truth[c])], "gap_probs_0_1_2plus": [round(float(x), 4) for x in Q[m]],
                     "true_gap": int(min(SLOT_ORDER[jaw].index(int(rows[ids[idx[c]]]["class16"]))
                                         - SLOT_ORDER[jaw].index(int(rows[ids[idx[a]]]["class16"])) - 1, 2))})
    if four:  # Fig. 3 layout: argmax -> ordered -> pair model -> ordered + gap term
        am = np.array([decode(jaw, c) for c in p.argmax(1)])
        panels = [("(a) Independent argmax", labels(am)), ("(b) Ordered assignment", labels(w0)),
                  ("(c) Pair model: empty positions", im_b), ("(d) Ordered + gap term", labels(wg))]
    else:
        panels = [("(a) Ordered, no gap term", labels(w0)), ("(b) Pair model: empty positions", im_b),
                  ("(c) Ordered + gap term", labels(wg))]
    hdr = max(30, width // 18)
    Wt = sum(im.width for _, im in panels) + 20 * (len(panels) - 1)
    fig = Image.new("RGB", (Wt, H + hdr), WHITE); d = ImageDraw.Draw(fig); fh = font(int(hdr * 0.6)); x = 0
    for tag, im in panels:
        fig.paste(im, (x, hdr)); bb = d.textbbox((0, 0), tag, font=fh)
        d.text((x + (im.width - (bb[2] - bb[0])) / 2, (hdr - (bb[3] - bb[1])) / 2 - bb[1]), tag, fill=(0, 0, 0), font=fh)
        x += im.width + 20
    OUT.mkdir(exist_ok=True)
    stem = f"gap_example_{patient}_{jaw}" + ("_4p" if four else "")
    fig.save(OUT / f"{stem}.png", dpi=(300, 300))
    for tag, im in panels:  # single panels too, for re-composition in the diagram tool
        im.save(OUT / f"{stem}_{tag[1]}.png", dpi=(300, 300))
    info = {"fold": k, "patient": patient, "jaw": jaw, "w": W_MAIN, "missing_teeth_1to6": missing_teeth(truth),
            "teeth_in_arch_order": [int(truth[i]) for i in order],
            "per_tooth": [{"gt": int(truth[i]), "no_gap": int(w0[i]), "with_gap": int(wg[i]),
                           "top2": [[decode(jaw, int(c)), round(float(p[i, c]), 4)] for c in np.argsort(-p[i])[:2]]}
                          for i in order],
            "consecutive_pairs": gaps}
    (OUT / f"{stem}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"no gap term: {(w0 == truth).sum()}/{len(truth)} correct | with gap term: {(wg == truth).sum()}/{len(truth)}")
    print("saved", OUT / f"{stem}.png", "+ single panels + json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["find", "draw"])
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--fold", type=int); ap.add_argument("--patient"); ap.add_argument("--jaw")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--four", action="store_true", help="Fig. 3 layout with an independent-argmax panel")
    a = ap.parse_args()
    if a.mode == "find":
        find(a.top)
    else:
        draw(a.fold, a.patient, a.jaw, a.width, a.four)


if __name__ == "__main__":
    main()
