"""
External test on AIHub (synthetic) with the IOP-Compass fold models, GROUND-TRUTH crops + GT jaw
(numbering ability under domain shift; the end-to-end AIHub table needs the IOP-trained detectors and
is a separate step). No AIHub image is used for training or selection.

Scoring (user decision 2026-11-26): AIHub annotates teeth 1-6 only; the 16-class models may still
predict 7 or 8 for an annotated tooth, which is simply scored as incorrect (no class masking).
Crops: ResNet/cropped_tooth/{orig_split}/{jaw}/{stem}_{fdi}.jpg (pad 10, same convention as IOP);
coords: ResNet/csv/features_groupkfold.csv (normalized, lower jaw Y-flipped, same frame as IOP -
verified 2026-11-26 from mean tooth centres).

Output: iop/results/e2e_aihub_gtcrop_{variant}[_hung|_raw]_fold{k}.json (record format of
iop/e2e_common.py; key "split|image|jaw"), analysed with iop/analyze_e2e_iop.py
Usage:  .venv/Scripts/python.exe -u iop/aihub_gtcrop_iop.py [--subset all|test] [--folds 0 1 2 3 4]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from e2e_common import record, save  # noqa: E402

CROPS = ROOT / "ResNet" / "cropped_tooth"
CSV = ROOT / "ResNet" / "csv" / "features_groupkfold.csv"


class AIHubTeeth(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(CROPS / r["orig_split"] / r["jaw"] / f"{r['image_name'][:-4]}_{r['fdi_number']}.jpg").convert("RGB")
        return T.eval_tf(img), torch.tensor([float(r[c]) for c in ("x1", "y1", "x2", "y2")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "test"], default="all")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variant", default="proposed")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if args.subset == "all" or r["cv_role"] == "test"]
    arch = defaultdict(list)
    for i, r in enumerate(rows):
        arch[f"{r['orig_split']}|{r['image_name']}|{r['jaw']}"].append(i)
    print(f"AIHub {args.subset}: {len(arch)} arches, {len(rows)} teeth", flush=True)
    tag = "aihub_gtcrop" if args.subset == "all" else "aihub_test_gtcrop"
    for k in args.folds:
        model = T.build(args.variant).to(device)
        model.load_state_dict(torch.load(T.MODEL_ROOT / args.variant / f"fold{k}" / "best.pth", map_location=device)); model.eval()
        P = []
        with torch.no_grad():
            for x, m in DataLoader(AIHubTeeth(rows), batch_size=256, num_workers=0):
                P.append(model(x.to(device), m.to(device)).cpu().numpy())
        P = np.concatenate(P)
        recs, hung, raw = {}, {}, {}
        for key, idx in arch.items():
            jaw = key.split("|")[2]
            p = P[idx]; meta = np.array([[float(rows[i][c]) for c in ("x1", "y1", "x2", "y2")] for i in idx])
            gt = [int(rows[i]["fdi_number"]) for i in idx]
            boxes = meta.tolist()  # identity "detections": GT crops
            for out, cls in ((recs, ordered(p, meta, jaw)), (hung, hungarian(p)), (raw, p.argmax(1))):
                out[key] = record(gt, boxes, boxes, [decode(jaw, c) for c in cls], p[np.arange(len(cls)), cls], jaw)
        name = f"{tag}_{args.variant}"
        save(name, k, recs); save(f"{name}_hung", k, hung); save(f"{name}_raw", k, raw)
        print(f"[{name} fold{k}] done", flush=True)


if __name__ == "__main__":
    main()
