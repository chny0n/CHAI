"""
Training-data efficiency on IOP-Compass (user decision 2026-11-26, option 1: shrink the NUMBERING stage
only). For each fraction f in {25%, 50%} and fold k, a random f of the fold-k TRAINING patients
(seed = 100 * pct + k; validation and test patients unchanged) is used to retrain
  - the proposed numbering classifier (same settings as iop/train_iop_kfold.py), and
  - Ghorbani et al.'s Stage-2 YOLOv8n-cls classifier (same settings as iop/ghorbani_iop_kfold.py),
both on the same patient subset. The detectors stay the full-data fold-k models. Evaluation is the
end-to-end protocol of Table I (iop/e2e_common.py):
  ours     -> iop/e2e_proposed_iop.py --model_root iop/model_lowdata/proposed_p{pct} --name proposed_p{pct}
  Ghorbani -> its full-data detector boxes (ghorbani_detprobs_fold{k}.pkl) re-classified by the
              low-data classifier, parabola jaw, its duplicate resolution -> e2e_ghorbani_p{pct}
Yoon et al. is not included (detection and numbering are one model).

Usage:  .venv/Scripts/python.exe -u iop/lowdata_iop.py [--pcts 25 50] [--folds 0 1 2 3 4]
"""
import argparse
import csv
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import ghorbani_iop_kfold as G  # noqa: E402
from e2e_common import RES, DET, gt_index, record, save, ghorbani_resolve, ghorbani_infer_jaw, FDI_TO_IDX  # noqa: E402
from evaluate_iop_jaw_parabola import classify as parabola  # noqa: E402

OUT = IOP_DIR / "model_lowdata"


def subset(rows, k, pct):
    train, val, test = T.split_fold(rows, k)
    pats = sorted({r["patient_id"] for r in train})
    rng = np.random.default_rng(100 * pct + k)
    keep = set(rng.choice(pats, size=round(len(pats) * pct / 100), replace=False).tolist())
    return [r for r in train if r["patient_id"] in keep], val, keep


def train_proposed(k, pct, rows, device):
    rdir = OUT / f"proposed_p{pct}" / f"fold{k}"
    if (rdir / "done.txt").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    train, val, keep = subset(rows, k, pct)
    print(f"\n=== low-data proposed p{pct} fold {k} | {len(keep)} patients, {len(train)} teeth ===", flush=True)
    tl = DataLoader(T.IOPTeeth(train, T.train_tf), batch_size=128, shuffle=True, num_workers=0)
    vl = DataLoader(T.IOPTeeth(val, T.eval_tf), batch_size=128, shuffle=False, num_workers=0)
    torch.manual_seed(k)
    model = T.build("proposed").to(device)
    crit, opt = nn.NLLLoss(), optim.Adam(model.parameters(), lr=1e-4)
    ck, best_p = rdir / "checkpoint.pth", rdir / "best.pth"
    best, bad, start, hist = 0.0, 0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, bad, start, hist = c["best_acc"], c["bad"], c["epoch"] + 1, c["hist"]
    for ep in range(start, 1000):
        if bad >= 10:
            break
        t0 = time.time(); model.train()
        for x, m, y in tl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad(); loss = crit(torch.log(model(x, m) + 1e-15), y); loss.backward(); opt.step()
        model.eval(); vc = vt = 0
        with torch.no_grad():
            for x, m, y in vl:
                vc += (model(x.to(device), m.to(device)).argmax(1).cpu() == y).sum().item(); vt += y.numel()
        va = vc / vt; hist.append(va)
        if va > best:
            best, bad = va, 0; T.safe_save(model.state_dict(), best_p)
        else:
            bad += 1
        T.safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                     "best_acc": best, "bad": bad, "hist": hist}, ck)
        print(f"[low-data proposed p{pct} fold{k}] ep {ep + 1} val {va:.4f} (best {best:.4f}, {bad}/10) {time.time() - t0:.0f}s", flush=True)
    (rdir / "done.txt").write_text(json.dumps({"best_val_acc": best, "n_patients": len(keep)}), encoding="utf-8")


def train_ghorbani(k, pct, rows, device, epochs=40):
    md = OUT / f"ghorbani_p{pct}" / f"fold{k}"; md.mkdir(parents=True, exist_ok=True)
    best_p, ck = md / "classify_best.pth", md / "checkpoint.pth"
    if (md / "done.txt").exists():
        return best_p
    _, _, keep = subset(rows, k, pct)
    _, va_p, _ = G.split_patients(rows, k)
    print(f"\n=== low-data ghorbani p{pct} fold {k} | {len(keep)} patients ===", flush=True)
    tl = DataLoader(G.Crops([r for r in rows if r["patient_id"] in keep], G.train_tf), batch_size=64, shuffle=True, num_workers=0)
    vl = DataLoader(G.Crops([r for r in rows if r["patient_id"] in va_p], G.eval_tf), batch_size=64, shuffle=False, num_workers=0)
    model = G.build_cls(device); crit = nn.CrossEntropyLoss(); opt = optim.Adam(model.parameters(), lr=1e-4)
    best, start, hist = 0.0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=device)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, start, hist = c["best_acc"], c["epoch"] + 1, c["hist"]
    for ep in range(start, epochs):
        t0 = time.time()
        G.run_epoch(model, tl, device, crit, opt, log_every=10**9, tag="Train")
        _, vaa, _ = G.run_epoch(model, vl, device, crit, optimizer=None, log_every=10**9, tag="Val")
        hist.append(vaa)
        if vaa > best:
            best = vaa; G.safe_save(model.state_dict(), best_p)
        G.safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                     "best_acc": best, "hist": hist}, ck)
        print(f"[low-data ghorbani p{pct} fold{k}] ep {ep + 1}/{epochs} val {vaa:.4f} (best {best:.4f}) {time.time() - t0:.0f}s", flush=True)
    (md / "done.txt").write_text(json.dumps({"best_val_acc": best, "n_patients": len(keep)}), encoding="utf-8")
    return best_p


def e2e_ghorbani(k, pct, cls_w, device):
    name = f"ghorbani_p{pct}"
    if (RES / f"e2e_{name}_fold{k}.json").exists():
        return
    with open(RES / f"ghorbani_detprobs_fold{k}.pkl", "rb") as fh:
        dp = pickle.load(fh)
    gt = gt_index()
    cls = G.build_cls(device); cls.load_state_dict(torch.load(cls_w, map_location=device)); cls.eval()
    recs = {}
    for key, (boxes, _probs, _dog, fdis) in dp.items():
        v = gt[key]; gt_boxes = [v["boxes"][str(f)] for f in fdis]
        if len(boxes) == 0:
            recs[key] = record(fdis, gt_boxes, [], [], [], None); continue
        probs = G.crop_and_classify(cv2.imread(str(DET / v["file"])), boxes, cls, device, G.eval_tf)
        pj = parabola([(b[0] + b[2]) / 2 for b in boxes], [(b[1] + b[3]) / 2 for b in boxes]) or ghorbani_infer_jaw(probs)
        final = ghorbani_resolve(boxes, probs, pj)
        recs[key] = record(fdis, gt_boxes, boxes, final, [probs[i, FDI_TO_IDX[int(f)]] for i, f in enumerate(final)], pj)
    save(name, k, recs)
    print(f"[low-data e2e {name} fold{k}] {len(recs)} arches", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcts", type=int, nargs="+", default=[25, 50])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = T.load_rows()
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        grows = list(csv.DictReader(f))
    for pct in args.pcts:
        for k in args.folds:
            train_proposed(k, pct, rows, device)
            e2e_ghorbani(k, pct, train_ghorbani(k, pct, grows, device), device)
        subprocess.run([sys.executable, "-u", str(IOP_DIR / "e2e_proposed_iop.py"), "--folds", *map(str, args.folds),
                        "--model_root", str(OUT / f"proposed_p{pct}"), "--name", f"proposed_p{pct}"], check=True)


if __name__ == "__main__":
    main()
