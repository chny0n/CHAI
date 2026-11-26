"""
Ghorbani et al. reimplementation on IOP-Compass, same 5 patient-level folds as iop/train_iop_kfold.py.
Per fold k (test patients never used for training or selection):
  Stage 1: class-agnostic YOLOv8n detector trained on fold-k train patients, best.pt chosen on the
           fold-k val patients (settings as comparison/ghorbani/train_detect_pool.py: 640, 10 epochs,
           batch 64, lr0 1e-4). A per-fold detector is required here because the test fold rotates.
  Stage 2: YOLOv8n-cls classifier over 32 FDI classes (11-18 ... 41-48), settings as
           train_classify_groupkfold.py (128x128, Adam 1e-4, batch 64, fixed 40 epochs, best-by-val),
           trained on the precropped GT teeth (iop/cropped_tooth, pad 10 = Ghorbani's CROP_PAD).
  Post:    Ghorbani's duplicate resolution (median-x split into halves, majority quadrant vote,
           greedy unique digit per half) as in comparison/ghorbani/evaluate.py, generalized from
           digits 1-6 to 1-8.
Evaluation (conditional on GT teeth and jaw, as for AIHub): detections are matched to GT boxes by
best-IoU (>= 0.5); unmatched GT teeth count as wrong (pred 0).
Outputs: iop/runs_ghorbani/det_fold{k}/..., iop/model_ghorbani/fold{k}/classify_best.pth,
         iop/results/ghorbani_preds_fold{k}.json  {row_id: predicted FDI (0 = undetected)}
         iop/results/ghorbani_detprobs_fold{k}.pkl

Usage:
    .venv/Scripts/python.exe -u iop/ghorbani_iop_kfold.py --folds 0 1 2 3 4
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
GH = ROOT / "comparison" / "ghorbani"
sys.path.insert(0, str(GH))
from evaluate import crop_and_classify, match_detections_to_gt  # noqa: E402
from train_classify import run_epoch, IMG_SIZE  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.tasks import ClassificationModel  # noqa: E402
sys.path.insert(0, str(IOP_DIR))
from prepare_iop_detection_data import split_patients, FDI32, FDI_TO_IDX  # noqa: E402

DET = IOP_DIR / "det_data"
RUNS = IOP_DIR / "runs_ghorbani"
MODELS = IOP_DIR / "model_ghorbani"
RES = IOP_DIR / "results"
CONF_THRESHOLD = 0.25
QUADS = {"upper": (1, 2), "lower": (3, 4)}

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
eval_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                              transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def safe_save(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


class Crops(Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(IOP_DIR / "cropped_tooth" / r["crop"]).convert("RGB")), FDI_TO_IDX[int(r["fdi_number"])]


def build_cls(device):
    m = ClassificationModel(cfg="yolov8n-cls.yaml", ch=3, nc=len(FDI32), verbose=False)
    m.load(YOLO(str(GH / "yolov8n-cls.pt")).model)
    return m.to(device)


def greedy_unique(sub, n_digits=8):
    """Ghorbani's per-half greedy: most-confident tooth first, each takes its best free digit."""
    n = sub.shape[0]
    out = sub.argmax(1).copy()
    if n <= 1 or n > n_digits or len(set(out.tolist())) == n:
        return out
    taken = set()
    for i in sorted(range(n), key=lambda i: -sub[i].max()):
        for d in np.argsort(-sub[i]):
            if d not in taken:
                out[i] = d; taken.add(int(d)); break
    return out


def resolve(det_boxes, det_probs, jaw):
    """comparison/ghorbani/evaluate.resolve_duplicates_for_image generalized to digits 1-8."""
    n = len(det_boxes)
    final = np.zeros(n, dtype=int)
    if n == 0:
        return final
    vq = QUADS[jaw]
    qcls = np.array([c // 10 for c in FDI32])
    masked = np.where(np.isin(qcls, vq)[None, :], det_probs, -np.inf)
    top_q = np.array(FDI32)[masked.argmax(1)] // 10
    xc = np.array([(b[0] + b[2]) / 2 for b in det_boxes])
    side = (xc >= np.median(xc)).astype(int)
    for s in (0, 1):
        idx = np.where(side == s)[0]
        if len(idx) == 0:
            continue
        counts = {q: int((top_q[idx] == q).sum()) for q in vq}
        q = max(counts, key=counts.get)
        if counts[q] == 0:
            q = min(vq) if s == 0 else max(vq)
        sub = det_probs[idx][:, [FDI_TO_IDX[q * 10 + d] for d in range(1, 9)]]
        final[idx] = q * 10 + greedy_unique(sub) + 1
    return final


def train_detector(k, device):
    name = f"det_fold{k}"; rd = RUNS / name
    if (rd / "done.txt").exists():
        return rd / "weights" / "best.pt"
    last = rd / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(GH / "yolov8n.pt") if (GH / "yolov8n.pt").exists() else "yolov8n.pt").train(
            data=str(DET / f"fold{k}" / "data.yaml"), imgsz=640, epochs=10, batch=64, lr0=0.0001,
            project=str(RUNS), name=name, exist_ok=True, workers=0, device=0 if device.type == "cuda" else "cpu")
    (rd / "done.txt").write_text("done\n", encoding="utf-8")
    return rd / "weights" / "best.pt"


def train_classifier(k, rows, device, epochs=40):
    md = MODELS / f"fold{k}"; md.mkdir(parents=True, exist_ok=True)
    best_p, ck = md / "classify_best.pth", md / "checkpoint.pth"
    if (md / "done.txt").exists():
        return best_p
    tr_p, va_p, _ = split_patients(rows, k)
    tl = DataLoader(Crops([r for r in rows if r["patient_id"] in tr_p], train_tf), batch_size=64, shuffle=True, num_workers=0)
    vl = DataLoader(Crops([r for r in rows if r["patient_id"] in va_p], eval_tf), batch_size=64, shuffle=False, num_workers=0)
    model = build_cls(device); crit = nn.CrossEntropyLoss(); opt = optim.Adam(model.parameters(), lr=1e-4)
    best, start, hist = 0.0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=device)
        model.load_state_dict(c["model_state"]); opt.load_state_dict(c["optimizer_state"])
        best, start, hist = c["best_acc"], c["epoch"] + 1, c["hist"]
    for ep in range(start, epochs):
        t0 = time.time()
        _, tra, _ = run_epoch(model, tl, device, crit, opt, log_every=10**9, tag="Train")
        _, vaa, _ = run_epoch(model, vl, device, crit, optimizer=None, log_every=10**9, tag="Val")
        hist.append(vaa)
        if vaa > best:
            best = vaa; safe_save(model.state_dict(), best_p)
        safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                   "best_acc": best, "hist": hist}, ck)
        print(f"[IOP ghorbani fold{k}] cls ep {ep + 1}/{epochs} train {tra:.4f} val {vaa:.4f} (best {best:.4f}) "
              f"{time.time() - t0:.0f}s", flush=True)
    (md / "done.txt").write_text(json.dumps({"best_val_acc": best}), encoding="utf-8")
    return best_p


def evaluate(k, rows, det_w, cls_w, device):
    out = RES / f"ghorbani_preds_fold{k}.json"
    if out.exists():
        return
    _, _, te_p = split_patients(rows, k)
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    det = YOLO(str(det_w)); cls = build_cls(device); cls.load_state_dict(torch.load(cls_w, map_location=device)); cls.eval()
    preds, detprobs = {}, {}
    for key, v in gt.items():
        pid, jaw = key.split("|")
        if pid not in te_p:
            continue
        img = cv2.imread(str(DET / v["file"]))
        r = det.predict(img, conf=CONF_THRESHOLD, verbose=False, device=0 if device.type == "cuda" else "cpu")[0]
        boxes = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
        fdis = [int(f) for f in v["boxes"]]
        matched, _, _ = match_detections_to_gt(boxes, [v["boxes"][str(f)] for f in fdis])
        dog = {g: d for d, g in matched}
        probs = crop_and_classify(img, boxes, cls, device, eval_tf)
        final = resolve(boxes, probs, jaw)
        detprobs[key] = (boxes, probs.astype(np.float32), dog, fdis)
        for gi, f in enumerate(fdis):
            preds[v["row_ids"][str(f)]] = int(final[dog[gi]]) if gi in dog else 0
    RES.mkdir(exist_ok=True)
    with open(RES / f"ghorbani_detprobs_fold{k}.pkl", "wb") as fh:
        pickle.dump(detprobs, fh)
    out.write_text(json.dumps(preds), encoding="utf-8")
    print(f"[IOP ghorbani fold{k}] evaluated {len(preds)} test teeth", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for k in args.folds:
        print(f"\n=== IOP ghorbani fold {k} ===", flush=True)
        det_w = train_detector(k, device)
        cls_w = train_classifier(k, rows, device)
        evaluate(k, rows, det_w, cls_w, device)


if __name__ == "__main__":
    main()
