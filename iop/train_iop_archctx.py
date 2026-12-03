"""
Modified numbering models for IOP-Compass, designed from iop/error_analysis_iop.py (2026-11-26):
78% of errors are a neighbouring digit on the same side (4<->5, 6<->7<->8), 57% of wrong labels are
a truly missing position, 21% of failed arches show a chain shift, and errors are over-confident
(median p 0.91). The per-tooth model sees one crop at a time and cannot compare a tooth with its
neighbours. Two variants (both keep the ResNet18 image branch, the coordinate MLP, the 16 classes and
the Hungarian assignment at inference):

  relpos   per-tooth classifier as the proposed model, with 6 arch-relative geometric features added
           to the 4 box coordinates (see rel_features), label smoothing 0.1, and tooth-dropout
           augmentation (randomly removing 1-2 teeth of a training arch, so that missing positions are
           also seen in arches that are complete)
  archctx  relpos + an arch-context module: the per-tooth features of all teeth of the arch attend to
           each other (2-layer Transformer encoder, d 256, 4 heads) before classification, so each
           tooth's prediction can use its neighbours' appearance and position

Model selection among proposed / relpos / archctx must use the VALIDATION patients only (val accuracy
after Hungarian assignment), never the test folds.

Training: arches as samples (batch 8 arches ~ 110 crops), Adam 1e-4, early stopping patience 10 on the
validation per-tooth accuracy after Hungarian assignment, same folds / validation patients as
iop/train_iop_kfold.py.
Outputs: iop/model_kfold/{variant}/fold{k}/best.pth
         iop/results/probs_{variant}_fold{k}.npy + rows_{variant}_fold{k}.json   (GT crops, test fold)
         iop/results/e2e_{variant}_fold{k}.json (+ _raw)  end-to-end on YOLO-seg detections, if available
Usage:   .venv/Scripts/python.exe -u iop/train_iop_archctx.py --variants relpos archctx
"""
import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from e2e_common import RES, DET, cap_detections, gt_index, record, save  # noqa: E402

N_CLASSES, N_REL = 16, 6


def rel_features(meta):
    """meta: (n, 4) normalized x1,y1,x2,y2 (lower jaw already Y-flipped). Returns (n, 6):
    rank of the center x within the arch, position along the arch (cumulative path length through the
    x-sorted centers, normalized to [0, 1]), area / width / height relative to the arch median, and
    the number of teeth in the arch / 16."""
    m = np.asarray(meta, float)
    n = len(m)
    cx, cy = (m[:, 0] + m[:, 2]) / 2, (m[:, 1] + m[:, 3]) / 2
    w, h = np.clip(m[:, 2] - m[:, 0], 1e-4, None), np.clip(m[:, 3] - m[:, 1], 1e-4, None)
    order = np.argsort(cx, kind="stable")
    rank = np.empty(n); rank[order] = np.arange(n) / max(n - 1, 1)
    pts = np.stack([cx[order], cy[order]], 1)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))] if n > 1 else np.zeros(1)
    s = np.empty(n); s[order] = seg / max(seg[-1], 1e-6)
    a = w * h
    return np.stack([rank, s, a / np.median(a), w / np.median(w), h / np.median(h), np.full(n, n / 16)], 1).astype(np.float32)


class ArchModel(nn.Module):
    def __init__(self, context, n_meta=4 + N_REL, d=256):
        super().__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.resnet.fc = nn.Identity()
        self.meta_fc = nn.Sequential(nn.Linear(n_meta, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU())
        self.context = context
        feat = 512 + 256
        if context:
            self.proj = nn.Sequential(nn.Linear(feat, d), nn.LayerNorm(d))
            layer = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2)
            feat += d
        self.head = nn.Sequential(nn.Linear(feat, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, N_CLASSES))

    def forward(self, img, meta, mask):
        """img (B, L, 3, H, W), meta (B, L, n_meta), mask (B, L) True = real tooth. Returns logits (B, L, C)."""
        B, L = mask.shape
        f = torch.zeros(B, L, 768, device=img.device)
        f[mask] = torch.cat([self.resnet(img[mask]), self.meta_fc(meta[mask])], 1)
        if self.context:
            ctx = self.encoder(self.proj(f), src_key_padding_mask=~mask)
            f = torch.cat([f, ctx], 2)
        return self.head(f)


class Arches(Dataset):
    def __init__(self, arches, tf, drop):
        self.arches, self.tf, self.drop = arches, tf, drop

    def __len__(self):
        return len(self.arches)

    def __getitem__(self, i):
        rs = self.arches[i]
        if self.drop and len(rs) > 6 and np.random.rand() < 0.5:  # tooth dropout
            keep = np.random.permutation(len(rs))[np.random.randint(1, 3):]
            rs = [rs[j] for j in sorted(keep)]
        meta = np.array([[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in rs], np.float32)
        meta = np.concatenate([meta, rel_features(meta)], 1)
        img = torch.stack([self.tf(Image.open(T.CROP_DIR / r["crop"]).convert("RGB")) for r in rs])
        return img, torch.from_numpy(meta), torch.tensor([int(r["class16"]) for r in rs]), [r["row_id"] for r in rs]


def collate(batch):
    L = max(b[0].shape[0] for b in batch)
    B = len(batch)
    img = torch.zeros(B, L, *batch[0][0].shape[1:]); meta = torch.zeros(B, L, batch[0][1].shape[1])
    y = torch.full((B, L), -100, dtype=torch.long); mask = torch.zeros(B, L, dtype=torch.bool)
    for i, (x, m, t, _) in enumerate(batch):
        n = x.shape[0]; img[i, :n] = x; meta[i, :n] = m; y[i, :n] = t; mask[i, :n] = True
    return img, meta, y, mask, [b[3] for b in batch]


def group(rows):
    a = defaultdict(list)
    for r in rows:
        a[(r["patient_id"], r["jaw"])].append(r)
    return list(a.values())


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); out = []
    for img, meta, y, mask, ids in loader:
        p = F.softmax(model(img.to(device), meta.to(device), mask.to(device)), -1).cpu().numpy()
        for i in range(len(ids)):
            n = int(mask[i].sum()); out.append((ids[i], p[i, :n], y[i, :n].numpy()))
    return out


def hung_acc(preds):
    ok = tot = 0
    for _, p, y in preds:
        ok += (hungarian(p) == y).sum(); tot += len(y)
    return ok / tot


def run(variant, k, rows, device, patience=10):
    rdir = T.MODEL_ROOT / variant / f"fold{k}"
    if (rdir / "done.txt").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    train, val, test = T.split_fold(rows, k)
    print(f"\n=== IOP {variant} fold {k} | {len(train)} / {len(val)} / {len(test)} teeth ===", flush=True)
    tl = DataLoader(Arches(group(train), T.train_tf, True), batch_size=8, shuffle=True, collate_fn=collate, num_workers=0)
    vl = DataLoader(Arches(group(val), T.eval_tf, False), batch_size=8, shuffle=False, collate_fn=collate, num_workers=0)
    torch.manual_seed(k); np.random.seed(k)
    model = ArchModel(context=variant == "archctx").to(device)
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
        t0 = time.time(); model.train(); cor = tot = 0
        for img, meta, y, mask, _ in tl:
            img, meta, y, mask = img.to(device), meta.to(device), y.to(device), mask.to(device)
            opt.zero_grad()
            logits = model(img, meta, mask)
            loss = F.cross_entropy(logits[mask], y[mask], label_smoothing=0.1)
            loss.backward(); opt.step()
            cor += (logits[mask].argmax(1) == y[mask]).sum().item(); tot += int(mask.sum())
        va = hung_acc(predict(model, vl, device)); hist.append(va)
        if va > best:
            best, bad = va, 0; T.safe_save(model.state_dict(), best_p)
        else:
            bad += 1
        T.safe_save({"epoch": ep, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                     "best_acc": best, "bad": bad, "hist": hist}, ck)
        print(f"[IOP {variant} fold{k}] ep {ep + 1} train {cor / tot:.4f} val(hung) {va:.4f} (best {best:.4f}, {bad}/{patience}) "
              f"{time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(torch.load(best_p, map_location=device))
    preds = predict(model, DataLoader(Arches(group(test), T.eval_tf, False), batch_size=8, collate_fn=collate), device)
    ids = [rid for a, _, _ in preds for rid in a]
    np.save(RES / f"probs_{variant}_fold{k}.npy", np.concatenate([p for _, p, _ in preds]))
    (RES / f"rows_{variant}_fold{k}.json").write_text(json.dumps(ids), encoding="utf-8")
    (rdir / "done.txt").write_text(json.dumps({"best_val_hung_acc": best, "epochs_run": len(hist),
                                               "best_epoch": int(np.argmax(hist)) + 1}), encoding="utf-8")
    print(f"[IOP {variant} fold{k}] done: best val(hung) {best:.4f}", flush=True)


@torch.no_grad()
def e2e(variant, k, device):
    """End-to-end on the fold-k YOLO-seg detections (same crops/coords as iop/e2e_proposed_iop.py)."""
    from e2e_proposed_iop import crops_and_meta
    pk = RES / f"yolo_seg_preds_fold{k}.pkl"
    if not pk.exists() or (RES / f"e2e_{variant}_fold{k}.json").exists():
        return
    with open(pk, "rb") as fh:
        seg = pickle.load(fh)
    model = ArchModel(context=variant == "archctx").to(device)
    model.load_state_dict(torch.load(T.MODEL_ROOT / variant / f"fold{k}" / "best.pth", map_location=device)); model.eval()
    from decoder_variants_iop import ordered
    gt = gt_index(); recs, hung, raw = {}, {}, {}
    for key, p in seg.items():
        v = gt[key]; fdis = [int(f) for f in v["boxes"]]; gb = [v["boxes"][str(f)] for f in fdis]
        boxes, jaw = np.asarray(p["boxes"]), p["pred_jaw"]
        if len(boxes) == 0 or jaw is None:
            recs[key] = hung[key] = raw[key] = record(fdis, gb, [], [], [], None); continue
        keep = cap_detections(p["conf"])  # > 16 detections -> 16 most confident (2026-11-28, as proposed)
        boxes, polys = boxes[keep], [p["polys"][i] for i in keep]
        x, m = crops_and_meta(Image.open(DET / v["file"]).convert("RGB"), polys, boxes, jaw)
        coords = m.numpy()
        m = torch.cat([m, torch.from_numpy(rel_features(coords))], 1)
        P = F.softmax(model(x[None].to(device), m[None].to(device), torch.ones(1, len(x), dtype=torch.bool, device=device)), -1)[0].cpu().numpy()
        for out, cls in ((recs, ordered(P, coords, jaw)), (hung, hungarian(P)), (raw, P.argmax(1))):
            out[key] = record(fdis, gb, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
    save(variant, k, recs); save(f"{variant}_hung", k, hung); save(f"{variant}_raw", k, raw)
    print(f"[e2e {variant} fold{k}] {len(recs)} arches", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["relpos", "archctx"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the code path")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    rows = T.load_rows()
    if args.smoke:
        keep = set(sorted({r["patient_id"] for r in rows})[:60])
        rows = [r for r in rows if r["patient_id"] in keep]
        for v in args.variants:
            m = ArchModel(context=v == "archctx")
            dl = DataLoader(Arches(group(rows)[:4], T.train_tf, True), batch_size=2, collate_fn=collate)
            img, meta, y, mask, _ = next(iter(dl))
            loss = F.cross_entropy(m(img, meta, mask)[mask], y[mask], label_smoothing=0.1); loss.backward()
            print(f"smoke {v}: loss {loss.item():.3f}, params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")
        return
    for v in args.variants:
        for k in args.folds:
            run(v, k, rows, device)
            e2e(v, k, device)


if __name__ == "__main__":
    main()
