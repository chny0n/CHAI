"""
Training-data efficiency for the arch-context numbering model (archctx, chosen on validation
2026-11-28). Sibling of iop/lowdata_iop.py: the same random 25% / 50% of the fold-k TRAINING patients
(lowdata_iop.subset, seed = 100 * pct + k; validation and test patients unchanged) retrain archctx with
the settings of iop/train_iop_archctx.py (arches as samples, label smoothing 0.1, tooth dropout,
early stopping patience 10 on validation accuracy after Hungarian). The detector stays the full-data
fold-k YOLOv8-seg. Evaluation: end-to-end on the fold-k YOLO-seg detections, same crops / cap /
decoders as iop/train_iop_archctx.e2e.

Outputs: iop/model_lowdata/archctx_p{pct}/fold{k}/best.pth
         iop/results/e2e_archctx_p{pct}[_hung|_raw]_fold{k}.json
Usage:   .venv/Scripts/python.exe -u iop/lowdata_archctx_iop.py [--pcts 25 50] [--folds 0 1 2 3 4]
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


def train(k, pct, rows, device, patience=10):
    rdir = OUT / f"archctx_p{pct}" / f"fold{k}"
    if (rdir / "done.txt").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    train_rows, val, keep = subset(rows, k, pct)
    print(f"\n=== low-data archctx p{pct} fold {k} | {len(keep)} patients, {len(train_rows)} teeth ===", flush=True)
    tl = DataLoader(AC.Arches(AC.group(train_rows), T.train_tf, True), batch_size=8, shuffle=True, collate_fn=AC.collate, num_workers=0)
    vl = DataLoader(AC.Arches(AC.group(val), T.eval_tf, False), batch_size=8, shuffle=False, collate_fn=AC.collate, num_workers=0)
    torch.manual_seed(k); np.random.seed(k)
    model = AC.ArchModel(context=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    ck, best_p = rdir / "checkpoint.pth", rdir / "best.pth"
    best, bad, start, hist = 0.0, 0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, bad, start, hist = c["best_acc"], c["bad"], c["epoch"] + 1, c["hist"]
    for ep in range(start, 1000):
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
        print(f"[low-data archctx p{pct} fold{k}] ep {ep + 1} val(hung) {va:.4f} (best {best:.4f}, {bad}/{patience}) "
              f"{time.time() - t0:.0f}s", flush=True)
    (rdir / "done.txt").write_text(json.dumps({"best_val_hung_acc": best, "n_patients": len(keep),
                                               "epochs_run": len(hist)}), encoding="utf-8")


@torch.no_grad()
def e2e(k, pct, device):
    from e2e_proposed_iop import crops_and_meta
    from decoder_variants_iop import ordered
    name = f"archctx_p{pct}"
    pk = RES / f"yolo_seg_preds_fold{k}.pkl"
    if (RES / f"e2e_{name}_fold{k}.json").exists():
        return
    with open(pk, "rb") as fh:
        seg = pickle.load(fh)
    model = AC.ArchModel(context=True).to(device)
    model.load_state_dict(torch.load(OUT / name / f"fold{k}" / "best.pth", map_location=device)); model.eval()
    gt = gt_index(); recs, hung, raw = {}, {}, {}
    for key, p in seg.items():
        v = gt[key]; fdis = [int(f) for f in v["boxes"]]; gb = [v["boxes"][str(f)] for f in fdis]
        boxes, jaw = np.asarray(p["boxes"]), p["pred_jaw"]
        if len(boxes) == 0 or jaw is None:
            recs[key] = hung[key] = raw[key] = record(fdis, gb, [], [], [], None); continue
        keep = cap_detections(p["conf"])
        boxes, polys = boxes[keep], [p["polys"][i] for i in keep]
        x, m = crops_and_meta(Image.open(DET / v["file"]).convert("RGB"), polys, boxes, jaw)
        coords = m.numpy()
        m = torch.cat([m, torch.from_numpy(AC.rel_features(coords))], 1)
        P = F.softmax(model(x[None].to(device), m[None].to(device), torch.ones(1, len(x), dtype=torch.bool, device=device)), -1)[0].cpu().numpy()
        for out, cls in ((recs, ordered(P, coords, jaw)), (hung, hungarian(P)), (raw, P.argmax(1))):
            out[key] = record(fdis, gb, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
    save(name, k, recs); save(f"{name}_hung", k, hung); save(f"{name}_raw", k, raw)
    print(f"[low-data e2e {name} fold{k}] {len(recs)} arches", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcts", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = T.load_rows()
    for pct in args.pcts:
        for k in args.folds:
            train(k, pct, rows, device)
            e2e(k, pct, device)


if __name__ == "__main__":
    main()
