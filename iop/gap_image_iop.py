"""
Idea 1 of the gap-aware decoder (exploratory, 2026-11-30): an image model of the space between two teeth.
For every pair of teeth consecutive along the arch (same angular order as gap_decoder_v2_iop.geometry),
the crop of the photo covering both GT boxes (union + 15% margin, 192x192) and the 20 geometric pair
features of gap_decoder_v2_iop.pair_feats are classified into the number of empty positions between the
two teeth, {0, 1, 2+}. ResNet18 (ImageNet) + feature MLP, plain cross-entropy (the decoder needs
probabilities, so no class reweighting), Adam 1e-4, early stopping on validation NLL (patience 3).
Trained per fold on the TRAINING patients, early-stopped on the validation patients; predictions are
cached for the validation and test arches and plugged into gap_decoder_v2_iop.py --pair-model image.

  --prep   build the crop cache iop/gap_crops/ (CPU, all arches once; IOP-Compass derived, not in git)
  --smoke  tiny CPU check of the training / prediction path
Outputs: iop/model_gap_image/fold{k}/best.pth, iop/results/gap_image_logp_fold{k}.json {"pid|jaw": (n-1, 3)}
Usage:   .venv/Scripts/python.exe -u iop/gap_image_iop.py --prep
         .venv/Scripts/python.exe -u iop/gap_image_iop.py --folds 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
from decoder_variants_iop import SLOT_ORDER  # noqa: E402
from gap_decoder_v2_iop import geometry, pair_feats, labels, arches_of, meta_of, G  # noqa: E402
from e2e_common import RES, DET  # noqa: E402

CROPS = IOP_DIR / "gap_crops"
MODELS = IOP_DIR / "model_gap_image"
SIZE = 192
FSCALE = np.array([1, 1, 1, 1, 1, 1, 1 / 3, 1 / 3, 1 / 3, 1, 1 / 16, 1, 1 / 2, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1, 1, 1], np.float32)
train_tf = transforms.Compose([transforms.ColorJitter(0.2, 0.2, 0.1), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def arch_key(pid, jaw):
    return f"{pid}|{jaw}"


def pair_table(rows):
    """[(arch key, r, crop file, label or -1, features)] for every consecutive pair of every arch"""
    out = []
    for (pid, jaw), rs in arches_of(rows).items():
        if not 2 <= len(rs) <= 16:
            continue
        g = geometry(meta_of(rs), jaw)
        slots = [SLOT_ORDER[jaw].index(int(rs[i]["class16"])) for i in g["order"]]
        pair, _, _ = labels(g, slots)
        X = np.nan_to_num(pair_feats(g), nan=0.0).astype(np.float32) * FSCALE
        fd = [int(rs[i]["fdi_number"]) for i in g["order"]]
        for r in range(len(rs) - 1):
            out.append((arch_key(pid, jaw), r, f"{pid}_{jaw}_{r:02d}.jpg", int(min(pair[r], G - 1)) if pair[r] >= 0 else -1,
                        X[r], (fd[r], fd[r + 1])))
    return out


def prep():
    rows = T.load_rows(); gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    CROPS.mkdir(exist_ok=True); tab = pair_table(rows); cur, img = None, None; t0 = time.time()
    for i, (key, r, fn, _, _, (fa, fb)) in enumerate(tab):
        if (CROPS / fn).exists():
            continue
        if key != cur:
            cur = key; img = Image.open(DET / gt[key]["file"]).convert("RGB")
        a, b = gt[key]["boxes"][str(fa)], gt[key]["boxes"][str(fb)]
        x1, y1, x2, y2 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
        mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        box = (int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(img.width, x2 + mx)), int(min(img.height, y2 + my)))
        img.crop(box).resize((SIZE, SIZE), Image.BILINEAR).save(CROPS / fn, quality=92)
        if i % 2000 == 0:
            print(f"prep {i}/{len(tab)} {time.time() - t0:.0f}s", flush=True)
    print(f"prep done: {len(tab)} pair crops in {CROPS}", flush=True)


class Pairs(Dataset):
    def __init__(self, tab, tf):
        self.tab, self.tf = tab, tf

    def __len__(self):
        return len(self.tab)

    def __getitem__(self, i):
        key, r, fn, y, x, _ = self.tab[i]
        return self.tf(Image.open(CROPS / fn).convert("RGB")), torch.from_numpy(x), y


class GapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); self.cnn.fc = nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512 + 64, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, G))

    def forward(self, img, x):
        return self.head(torch.cat([self.cnn(img), self.mlp(x)], 1))


@torch.no_grad()
def predict(model, tab, device):
    model.eval(); out = []
    for img, x, _ in DataLoader(Pairs(tab, eval_tf), batch_size=128, num_workers=0):
        out.append(F.log_softmax(model(img.to(device), x.to(device)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, G))


def run(k, rows, device, patience=3, max_epochs=15):
    tr, va, te = T.split_fold(rows, k)
    ttr = [t for t in pair_table(tr) if t[3] >= 0]; tva = pair_table(va); tte = pair_table(te)
    tva_l = [t for t in tva if t[3] >= 0]
    print(f"=== gap image fold {k}: train pairs {len(ttr)} (labels {np.bincount([t[3] for t in ttr], minlength=G).tolist()}), "
          f"val {len(tva)}, test {len(tte)} ===", flush=True)
    d = MODELS / f"fold{k}"; d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(k); np.random.seed(k)
    model = GapNet().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    tl = DataLoader(Pairs(ttr, train_tf), batch_size=64, shuffle=True, num_workers=0)
    yv = torch.tensor([t[3] for t in tva_l])
    best, bad = np.inf, 0
    for ep in range(max_epochs):
        t0 = time.time(); model.train()
        for img, x, y in tl:
            opt.zero_grad(); loss = F.cross_entropy(model(img.to(device), x.to(device)), y.to(device)); loss.backward(); opt.step()
        lv = predict(model, tva_l, device); nll = float(F.nll_loss(torch.from_numpy(lv), yv))
        rec1 = float(((lv.argmax(1) == 1) & (yv.numpy() == 1)).sum() / max((yv.numpy() == 1).sum(), 1))
        print(f"[gap image fold{k}] ep {ep + 1} val NLL {nll:.4f} recall(1 empty) {rec1:.3f} {time.time() - t0:.0f}s", flush=True)
        if nll < best:
            best, bad = nll, 0; torch.save(model.state_dict(), d / "best.pth")
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(d / "best.pth", map_location=device))
    cache = {}
    for tab in (tva, tte):
        lp = predict(model, tab, device)
        for (key, r, *_), v in zip(tab, lp):
            cache.setdefault(key, {})[r] = v.tolist()
    out = {key: [v[r] for r in sorted(v)] for key, v in cache.items()}
    (RES / f"gap_image_logp_fold{k}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"[gap image fold{k}] done, best val NLL {best:.4f}", flush=True)


_CACHE = {}


def load_pair_logp(k, key, g):
    """for gap_decoder_v2_iop --pair-model image: (n-1, G) log-probabilities of arch key = (pid, jaw)"""
    if k not in _CACHE:
        _CACHE[k] = json.loads((RES / f"gap_image_logp_fold{k}.json").read_text(encoding="utf-8"))
    lp = np.array(_CACHE[k][arch_key(*key)], float)
    assert len(lp) == g["n"] - 1, (key, len(lp), g["n"])
    return lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.prep:
        prep(); return
    rows = T.load_rows()
    if args.smoke:
        tab = [t for t in pair_table(rows[:400]) if t[3] >= 0][:16]
        m = GapNet(); img, x, y = next(iter(DataLoader(Pairs(tab, train_tf), batch_size=8)))
        loss = F.cross_entropy(m(img, x), y); loss.backward()
        print(f"smoke: batch {tuple(img.shape)}, feats {tuple(x.shape)}, labels {y.tolist()}, loss {loss.item():.3f}")
        print("predict", predict(m, tab[:4], torch.device("cpu")).shape); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for k in args.folds:
        run(k, rows, device)


if __name__ == "__main__":
    main()
