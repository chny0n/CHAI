"""
Training-data efficiency for the MAIN model, REVISED 2026-12-02 (user decision "B"): relpos numbering
model (per-tooth + 6 arch-relative geometric features, no Transformer, no spacing features) + pair-gap term in
the anatomically ordered DP (w = 0.5, chosen on validation; iop/val_select_relpos_iop.py). Sibling of
iop/lowdata_relpos_iop.py / lowdata_archctx_iop.py (production files untouched). Must NOT import
train_iop_archgap (it patches train_iop_archctx).

Same random 25% / 50% of the fold-k TRAINING patients as every other low-data run
(lowdata_iop.subset, seed = 100 * pct + k; validation and test patients unchanged). On that subset:
  - relpos is retrained with the settings of iop/train_iop_archctx.py variant relpos (arches as
    samples, label smoothing 0.1, tooth dropout, Adam 1e-4, early stopping patience 10 on validation
    accuracy after Hungarian)
  - the pair-gap model is refit on the SAME subset (gap_decoder_iop.train_gap_model), so the low-data
    condition applies to every trained component of the numbering stage
The detector stays the full-data fold-k YOLOv8n-seg (old detector, decision A-1), as for the other
low-data runs. Evaluation: end-to-end on the fold-k YOLO-seg detections, same crops / cap as
lowdata_archctx_iop.e2e.

Outputs: iop/model_lowdata/relpos_p{pct}/fold{k}/best.pth
         iop/results/e2e_relpos_p{pct}{,_w0,_hung,_raw}_fold{k}.json
           ''   ordered + gap term (w = 0.5)  <- the main model
           _w0  ordered assignment only, _hung Hungarian, _raw argmax
Usage:   .venv/Scripts/python.exe -u iop/lowdata_relpos_iop.py [--pcts 25 50] [--folds 0 1 2 3 4]
         .venv/Scripts/python.exe -u iop/lowdata_relpos_iop.py --smoke   (CPU code-path check, nothing saved)
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as AC  # noqa: E402
from lowdata_iop import subset, OUT  # noqa: E402
from e2e_common import RES, DET, cap_detections, gt_index, record, save  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402

W_MAIN = 0.5
NAMES = ("", "_w0", "_hung", "_raw")


def train(k, pct, rows, device, patience=10, max_epochs=1000, rdir=None, arches=None):
    rdir = rdir or OUT / f"relpos_p{pct}" / f"fold{k}"
    if (rdir / "done.txt").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    train_rows, val, keep = subset(rows, k, pct)
    tr_a, va_a = AC.group(train_rows), AC.group(val)
    if arches:  # smoke
        tr_a, va_a = tr_a[:arches], va_a[:arches]
    print(f"\n=== low-data relpos p{pct} fold {k} | {len(keep)} patients, {len(train_rows)} teeth ===", flush=True)
    tl = DataLoader(AC.Arches(tr_a, T.train_tf, True), batch_size=8, shuffle=True, collate_fn=AC.collate, num_workers=0)
    vl = DataLoader(AC.Arches(va_a, T.eval_tf, False), batch_size=8, shuffle=False, collate_fn=AC.collate, num_workers=0)
    torch.manual_seed(k); np.random.seed(k)
    model = AC.ArchModel(context=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    ck, best_p = rdir / "checkpoint.pth", rdir / "best.pth"
    best, bad, start, hist = 0.0, 0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, bad, start, hist = c["best_acc"], c["bad"], c["epoch"] + 1, c["hist"]
    for ep in range(start, max_epochs):
        if bad >= patience:
            break
        t0 = time.time(); model.train()
        for img, meta, y, mask, _ in tl:
            img, meta, y, mask = img.to(device), meta.to(device), y.to(device), mask.to(device)
            opt.zero_grad()
            logits = model(img, meta, mask)
            F.cross_entropy(logits[mask], y[mask], label_smoothing=0.1).backward(); opt.step()
        va = AC.hung_acc(AC.predict(model, vl, device)); hist.append(va)
        if va > best:
            best, bad = va, 0; T.safe_save(model.state_dict(), best_p)
        else:
            bad += 1
        T.safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                     "best_acc": best, "bad": bad, "hist": hist}, ck)
        print(f"[low-data relpos p{pct} fold{k}] ep {ep + 1} val(hung) {va:.4f} (best {best:.4f}, {bad}/{patience}) "
              f"{time.time() - t0:.0f}s", flush=True)
    (rdir / "done.txt").write_text(json.dumps({"best_val_hung_acc": best, "n_patients": len(keep),
                                               "epochs_run": len(hist)}), encoding="utf-8")


@torch.no_grad()
def e2e(k, pct, rows, device, model_dir=None, limit=None):
    from e2e_proposed_iop import crops_and_meta
    from decoder_variants_iop import ordered
    from gap_decoder_iop import train_gap_model, pair_features, gap_ordered
    name = f"relpos_p{pct}"
    if limit is None and all((RES / f"e2e_{name}{s}_fold{k}.json").exists() for s in NAMES):
        return
    train_rows, _, _ = subset(rows, k, pct)
    gm = train_gap_model(train_rows)[0]  # pair model on the same low-data subset
    with open(RES / f"yolo_seg_preds_fold{k}.pkl", "rb") as fh:
        seg = pickle.load(fh)
    model = AC.ArchModel(context=False).to(device)
    model.load_state_dict(torch.load((model_dir or OUT / name / f"fold{k}") / "best.pth", map_location=device)); model.eval()
    gt = gt_index(); outs = [dict() for _ in NAMES]
    for key, p in list(seg.items())[:limit]:
        v = gt[key]; fdis = [int(f) for f in v["boxes"]]; gb = [v["boxes"][str(f)] for f in fdis]
        boxes, jaw = np.asarray(p["boxes"]), p["pred_jaw"]
        if len(boxes) == 0 or jaw is None:
            for o in outs:
                o[key] = record(fdis, gb, [], [], [], None)
            continue
        keep = cap_detections(p["conf"])
        boxes, polys = boxes[keep], [p["polys"][i] for i in keep]
        x, m = crops_and_meta(Image.open(DET / v["file"]).convert("RGB"), polys, boxes, jaw)
        coords = m.numpy()
        m = torch.cat([m, torch.from_numpy(AC.rel_features(coords))], 1)
        P = F.softmax(model(x[None].to(device), m[None].to(device), torch.ones(1, len(x), dtype=torch.bool, device=device)), -1)[0].cpu().numpy()
        if len(coords) >= 2:
            _, Fp = pair_features(coords[:, :4].astype(float), jaw)
            gl = np.log(np.clip(gm.predict_proba(Fp), 1e-6, 1))
            main = gap_ordered(P, coords[:, :4].astype(float), jaw, gl, W_MAIN)
        else:
            main = P.argmax(1)
        for o, cls in zip(outs, (main, ordered(P, coords, jaw), hungarian(P), P.argmax(1))):
            o[key] = record(fdis, gb, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
    em = [np.mean([r["gt"] == r["pred"] for r in o.values()]) for o in outs]
    print(f"[low-data e2e {name} fold{k}] {len(outs[0])} arches | " + "  ".join(f"{s or 'main'} EM {e * 100:.2f}" for s, e in zip(NAMES, em)), flush=True)
    if limit is None:
        for s, o in zip(NAMES, outs):
            save(f"{name}{s}", k, o)


def smoke():
    import tempfile
    rows = T.load_rows(); dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "fold0"
        train(0, 25, rows, dev, patience=1, max_epochs=1, rdir=rd, arches=4)
        assert (rd / "best.pth").exists()
        e2e(0, 25, rows, dev, model_dir=rd, limit=3)
    print("smoke OK (nothing saved)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcts", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = T.load_rows()
    for pct in args.pcts:
        for k in args.folds:
            train(k, pct, rows, device)
            e2e(k, pct, rows, device)


if __name__ == "__main__":
    main()
