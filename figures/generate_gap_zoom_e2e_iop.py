"""
END-TO-END version of the zoomed gap-term figure (Fig. 3, 2026-12-02, user decision: example from the end-to-end
pipeline). The numbers come from the web tool's /api/main (server_iop.py = the paper's main pipeline: old
YOLOv8n-seg detections -> parabola jaw -> relpos -> ordered + gap term, w = 0.5), patient in its TEST fold.
Same design as generate_gap_zoom_iop.py (GT-crop version, not edited): zoom on the teeth around the predicted gap
whose neighbours the gap term corrects; gray = correct and unchanged, red = wrong, green = corrected, orange = gap.
Boxes are the DETECTED boxes. Output outside the public repo:
  C:/Users/chnyon/Desktop/figures_iop/gap_zoom_e2e_{patient}_{jaw}[_row][_{a..d}].png  (+ .json with the numbers)
Usage: .venv/Scripts/python.exe figures/generate_gap_zoom_e2e_iop.py --patient Patient_193 --jaw lower [--row]
"""
import argparse
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server_iop as S  # noqa: E402

RED, GREEN, GRAY, ORANGE, BLACK, WHITE = (210, 40, 40), (30, 150, 60), (90, 95, 105), (235, 130, 0), (0, 0, 0), (255, 255, 255)
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def font(size):
    for f in ("segoeuib.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="Patient_193"); ap.add_argument("--jaw", default="lower")
    ap.add_argument("--width", type=int, default=900); ap.add_argument("--row", action="store_true")
    a = ap.parse_args()
    f = S.DET / S.GT[f"{a.patient}|{a.jaw}"]["file"]
    d = S.app.test_client().post("/api/main", data={"image": (io.BytesIO(f.read_bytes()), f.name), "image_name": f.name,
                                                    "fold": "auto", "input": "det"}, content_type="multipart/form-data").get_json()
    assert d["success"] and d["summary"]["gap"]["exact"], d.get("summary")
    T, order = d["teeth"], d["order"]
    gt = [t["gt"] for t in T]; am = [t["pred"]["raw"] for t in T]; w0 = [t["pred"]["ordered"] for t in T]; wg = [t["pred"]["gap"] for t in T]
    # predicted gap whose following teeth the gap term corrects (largest number of corrected teeth right after it)
    best = None
    for j, p in enumerate(d["pairs"]):
        if p["g"] < 1:
            continue
        after = [order[r] for r in range(j + 1, len(order))]
        run = []
        for i in after:  # wrong teeth starting RIGHT after the gap
            if w0[i] != gt[i]:
                run.append(i)
            else:
                break
        before = [order[r] for r in range(j, -1, -1)]
        runb = []
        for i in before:  # wrong teeth ending right before the gap
            if w0[i] != gt[i]:
                runb.append(i)
            else:
                break
        cand = (len(run), j, run, "after") if len(run) >= len(runb) else (len(runb), j, runb, "before")
        if best is None or cand[0] > best[0]:
            best = cand
    _, m, fixed, side = best
    ia, ib = order[m], order[m + 1]
    if side == "after":
        focus = ([order[m - 1]] if m >= 1 else []) + [ia] + fixed
    else:
        focus = fixed + [ib] + ([order[m + 2]] if m + 2 < len(order) else [])
    focus = list(dict.fromkeys(focus))
    img = Image.open(f).convert("RGB")
    bxs = {i: T[i]["box"] for i in focus}
    fx1 = min(b[0] for b in bxs.values()); fy1 = min(b[1] for b in bxs.values()); fx2 = max(b[2] for b in bxs.values()); fy2 = max(b[3] for b in bxs.values())
    mg = 0.10 * max(fx2 - fx1, fy2 - fy1); top = mg + 0.14 * (fy2 - fy1)
    mx_ = 0.03 * (fx2 - fx1) if a.row else mg
    crop = (int(max(0, fx1 - mx_)), int(max(0, fy1 - top)), int(min(img.width, fx2 + mx_)), int(min(img.height, fy2 + mg)))
    s = a.width / (crop[2] - crop[0]); H = int((crop[3] - crop[1]) * s)
    base = img.crop(crop).resize((a.width, H), Image.LANCZOS)
    ftag = font(max(36, a.width // 11)); lw = max(8, a.width // 80)

    def bx(i):
        b = T[i]["box"]
        return [(b[0] - crop[0]) * s, (b[1] - crop[1]) * s, (b[2] - crop[0]) * s, (b[3] - crop[1]) * s]

    def tag(dr, b, txt, col):
        bb = dr.textbbox((0, 0), txt, font=ftag); w_, h_ = bb[2] - bb[0], bb[3] - bb[1]; pad = max(4, a.width // 150)
        x0, y0 = b[0], b[1] - h_ - 2 * pad - lw
        if y0 < 0:
            x0, y0 = b[0] + lw, b[1] + lw
        dr.rectangle((x0, y0, x0 + w_ + 2 * pad, y0 + h_ + 2 * pad), fill=WHITE)
        dr.text((x0 + pad - bb[0], y0 + pad - bb[1]), txt, fill=col, font=ftag)

    def numbered(pred, fix=False):
        im = base.copy(); dr = ImageDraw.Draw(im)
        for i in focus:
            col = (GREEN if fix and w0[i] != gt[i] and pred[i] == gt[i] else GRAY) if pred[i] == gt[i] else RED
            b = bx(i); dr.rectangle(b, outline=col, width=lw); tag(dr, b, str(pred[i]), col)
        return im

    im_c = base.copy(); dr = ImageDraw.Draw(im_c)
    for i in focus:
        dr.rectangle(bx(i), outline=GRAY, width=lw)
    ca = ((bx(ia)[0] + bx(ia)[2]) / 2, (bx(ia)[1] + bx(ia)[3]) / 2); cb = ((bx(ib)[0] + bx(ib)[2]) / 2, (bx(ib)[1] + bx(ib)[3]) / 2)
    dr.line([ca, cb], fill=ORANGE, width=max(5, a.width // 130) * 2)  # gap line keeps its earlier thickness
    p = d["pairs"][m]; g = p["g"]; gtxt = f"g = {'2+' if g == 2 else g}"
    bb = dr.textbbox((0, 0), gtxt, font=ftag); mxp, myp = (ca[0] + cb[0]) / 2, (ca[1] + cb[1]) / 2; pad = max(4, a.width // 150)
    dr.rectangle((mxp + 10, myp - (bb[3] - bb[1]) / 2 - pad, mxp + 10 + bb[2] - bb[0] + 2 * pad, myp + (bb[3] - bb[1]) / 2 + pad), fill=WHITE)
    dr.text((mxp + 10 + pad - bb[0], myp - (bb[3] - bb[1]) / 2 - bb[1]), gtxt, fill=ORANGE, font=ftag)

    ta, tb = gt[ia], gt[ib]
    dupnum = next((am[i] for i in focus if am[i] != gt[i] and am.count(am[i]) > 1), None)
    holders = [i for i in focus if am[i] == dupnum]
    pr = lambda i, fdi: T[i]["probs"][str(fdi)] * 100  # noqa: E731
    keep_t = [i for i in focus if i not in fixed and i not in (ia, ib)] + ([ia] if side == "after" else [ib])
    last = fixed[-1]
    if a.row:
        panels = [("(a) Argmax", numbered(am), f"P(FDI {dupnum}) = " + ", ".join(f"{pr(i, dupnum):.1f}%" for i in holders),
                   f"\u2192 FDI {dupnum} duplicated", RED),
                  ("(b) Ordered assignment", numbered(w0), "Duplicate removed",
                   "\u2192 FDI " + ", ".join(str(w0[i]) for i in fixed) + ": shifted by one", RED),
                  ("(c) Pair model", im_c, f"Teeth {ta}\u2013{tb}: P(g = {g}) = {p['probs'][g] * 100:.1f}%",
                   f"\u2192 Skip {g} position{'s' if g > 1 else ''}", ORANGE),
                  ("(d) Ordered + gap term", numbered(wg, fix=True), f"Tooth {gt[keep_t[-1]]} unchanged",
                   "\u2192 FDI " + ", ".join(str(wg[i]) for i in fixed) + f" (P(FDI {gt[last]}) = {pr(last, gt[last]):.1f}%)", GREEN)]
        fh = font(max(30, a.width // 13)); ft = font(max(26, a.width // 17))
    else:
        panels = [(f"(a) Independent argmax: FDI {dupnum} duplicated", numbered(am),
                   f"P(FDI {dupnum}): " + ", ".join(f"Tooth {gt[i]} = {pr(i, dupnum):.1f}%" for i in holders),
                   f"\u2192 Both teeth map to FDI {dupnum}, impossible within one arch", RED),
                  ("(b) Ordered assignment: Shifted by one position", numbered(w0),
                   f"Duplicate removed, but no position is left empty after tooth {ta}",
                   "\u2192 " + ", ".join(f"Tooth {gt[i]} = FDI {w0[i]}" for i in fixed), RED),
                  ("(c) Pair model: One empty position predicted", im_c, f"Between teeth {ta} and {tb}: P(g = {g}) = {p['probs'][g] * 100:.1f}%",
                   f"\u2192 {g} position{'s' if g > 1 else ''} must be skipped between them", ORANGE),
                  (f"(d) Ordered + gap term: Position {ta + 1} skipped", numbered(wg, fix=True), f"Tooth {gt[keep_t[-1]]}: Keeps FDI {gt[keep_t[-1]]} (unchanged)",
                   "\u2192 " + ", ".join(f"Tooth {gt[i]} = FDI {wg[i]}" for i in fixed) + f" (P(FDI {gt[last]}) = {pr(last, gt[last]):.1f}%)", GREEN)]
        fh = font(max(22, a.width // 26)); ft = font(max(20, a.width // 30))
    gap_y = max(10, a.width // 60); outp = []
    for title, im, l1, l2, col in panels:
        d0 = ImageDraw.Draw(im); tb_ = d0.textbbox((0, 0), "(Agdpq)", font=fh); lh = d0.textbbox((0, 0), "Ag", font=ft)
        th, l_h = tb_[3] - tb_[1], lh[3] - lh[1]
        pan = Image.new("RGB", (a.width, th + gap_y + im.height + 2 * l_h + 4 * gap_y), WHITE); dp = ImageDraw.Draw(pan)
        dp.text((0, -tb_[1]), title, fill=BLACK, font=fh); pan.paste(im, (0, th + gap_y))
        y = th + gap_y + im.height + gap_y
        dp.text((0, y - lh[1]), l1, fill=GRAY, font=ft); dp.text((0, y + l_h + gap_y - lh[1]), l2, fill=col, font=ft)
        outp.append(pan)
    stem = f"gap_zoom_e2e_{a.patient}_{a.jaw}" + ("_row" if a.row else "")
    OUT.mkdir(exist_ok=True)
    for t_, pn in zip("abcd", outp):
        pn.save(OUT / f"{stem}_{t_}.png", dpi=(300, 300))
    sep = 3 * gap_y; ph = max(pn.height for pn in outp)
    if a.row:
        fig = Image.new("RGB", (4 * a.width + 3 * sep, ph), WHITE)
        for n, pn in enumerate(outp):
            fig.paste(pn, (n * (a.width + sep), 0))
    else:
        fig = Image.new("RGB", (2 * a.width + sep, 2 * ph + sep), WHITE)
        for n, pn in enumerate(outp):
            fig.paste(pn, ((n % 2) * (a.width + sep), (n // 2) * (ph + sep)))
    fig.save(OUT / f"{stem}.png", dpi=(300, 300))
    info = {"fold": d["fold"], "summary": d["summary"], "missing_1to6": d["gt"]["missing_1to6"],
            "argmax_duplicates": sorted({x for x in am if am.count(x) > 1}), "focus_gt": [gt[i] for i in focus],
            "gap_pair": [ta, tb, p["probs"]], "all_gaps": [[gt[q["a"]], gt[q["b"]], q["probs"]] for q in d["pairs"] if q["g"] >= 1],
            "dup_probs": {str(gt[i]): pr(i, dupnum) for i in holders}, "last_true_prob": [gt[last], pr(last, gt[last])],
            "n_teeth": len(T)}
    (OUT / f"{stem}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for t_, _, l1, l2, _ in panels:
        print(t_, "|", l1, "|", l2)
    print(json.dumps(info))
    print("saved", OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
