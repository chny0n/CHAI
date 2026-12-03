"""
[2026-11-30 copy of aihub_gtcrop_archctx_iop.py that also accepts --variant archaug]
AIHub external test with GROUND-TRUTH crops + GT jaw for the arch-level numbering models of
iop/train_iop_archctx.py (relpos / archctx; archctx chosen on validation 2026-11-28). Sibling of
iop/aihub_gtcrop_iop.py (per-tooth models): same crops, coords, arch set, decoders and scoring; the
whole arch is passed at once with the 6 arch-relative features. No AIHub image is used for training
or selection.

Output: iop/results/e2e_aihub_gtcrop_{variant}[_hung|_raw]_fold{k}.json
Usage:  .venv/Scripts/python.exe -u iop/aihub_gtcrop_archctx_iop.py [--variant archctx] [--subset all|test]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as AC  # noqa: E402
from aihub_gtcrop_iop import AIHubTeeth, CSV  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from e2e_common import RES, record, save  # noqa: E402

BATCH = 16  # arches per forward pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "test"], default="all")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variant", default="archctx", choices=["relpos", "archctx", "archaug"])
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N arches, output not saved")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    with open(CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if args.subset == "all" or r["cv_role"] == "test"]
    arch = defaultdict(list)
    for i, r in enumerate(rows):
        arch[f"{r['orig_split']}|{r['image_name']}|{r['jaw']}"].append(i)
    keys = list(arch)[: args.limit] if args.limit else list(arch)
    print(f"AIHub {args.subset}: {len(keys)} arches", flush=True)
    tag = "aihub_gtcrop" if args.subset == "all" else "aihub_test_gtcrop"
    name = f"{tag}_{args.variant}"
    ds = AIHubTeeth(rows)
    for k in args.folds:
        if not args.limit and (RES / f"e2e_{name}_fold{k}.json").exists():
            print(f"[{name} fold{k}] exists - skipped"); continue
        model = AC.ArchModel(context=args.variant in ("archctx", "archaug")).to(device)
        model.load_state_dict(torch.load(T.MODEL_ROOT / args.variant / f"fold{k}" / "best.pth", map_location=device)); model.eval()
        recs, hung, raw = {}, {}, {}
        for b0 in range(0, len(keys), BATCH):
            chunk = keys[b0:b0 + BATCH]
            items = [[ds[i] for i in arch[key]] for key in chunk]
            L = max(len(it) for it in items)
            img = torch.zeros(len(chunk), L, *items[0][0][0].shape); meta = torch.zeros(len(chunk), L, 4 + AC.N_REL)
            mask = torch.zeros(len(chunk), L, dtype=torch.bool)
            for j, it in enumerate(items):
                n = len(it); m4 = torch.stack([t[1] for t in it])
                img[j, :n] = torch.stack([t[0] for t in it])
                meta[j, :n] = torch.cat([m4, torch.from_numpy(AC.rel_features(m4.numpy()))], 1); mask[j, :n] = True
            with torch.no_grad():
                P = torch.softmax(model(img.to(device), meta.to(device), mask.to(device)), -1).cpu().numpy()
            for j, key in enumerate(chunk):
                idx = arch[key]; n = len(idx); p = P[j, :n]; jaw = key.split("|")[2]
                m = meta[j, :n, :4].numpy()
                gt = [int(rows[i]["fdi_number"]) for i in idx]
                boxes = m.tolist()  # identity "detections": GT crops
                for out, cls in ((recs, ordered(p, m, jaw)), (hung, hungarian(p)), (raw, p.argmax(1))):
                    out[key] = record(gt, boxes, boxes, [decode(jaw, c) for c in cls], p[np.arange(len(cls)), cls], jaw)
            if (b0 // BATCH) % 500 == 0:
                print(f"[{name} fold{k}] {b0 + len(chunk)}/{len(keys)}", flush=True)
        if args.limit:
            acc = np.mean([g == q for r in recs.values() for g, q in zip(r["gt"], r["pred"])]) * 100
            print(f"[{name} fold{k}] smoke {len(recs)} arches, tooth acc {acc:.2f}", flush=True); continue
        save(name, k, recs); save(f"{name}_hung", k, hung); save(f"{name}_raw", k, raw)
        print(f"[{name} fold{k}] done", flush=True)


if __name__ == "__main__":
    main()
