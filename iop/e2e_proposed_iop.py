"""
END-TO-END proposed pipeline on IOP-Compass (photo in -> FDI numbers out), per fold k:
  (i)   YOLOv8-seg detections on the test photo (iop/results/yolo_seg_preds_fold{k}.pkl, written by
        iop/yolo_seg_iop_kfold.py) -> jaw by parabola fit on the predicted mask centroids
  (ii)  each detection cropped like the training crops (int polygon bbox, pad 10, JPEG q95 round trip),
        normalized coords from the predicted polygon with the Y-flip of the PREDICTED jaw
        (functions/features/coords_chai.py) -> fold-k numbering model (iop/model_kfold/proposed/fold{k})
  (iii) order-constrained assignment over the 16 classes (iop/decoder_variants_iop.ordered; adopted as
        the proposed decoder 2026-11-26, chosen on validation) -> FDI via the predicted jaw
  Before (ii), an arch with more than 16 detections keeps only the 16 most confident ones
  (e2e_common.cap_detections, 2026-11-28); otherwise the decoder had to fall back to argmax there.
Scored with the shared end-to-end rule (iop/e2e_common.py). Also writes the capacity-1 Hungarian
decoding as "{name}_hung" and raw argmax as "{name}_raw" (ablation).

Usage:  .venv/Scripts/python.exe -u iop/e2e_proposed_iop.py [--folds 0 1 2 3 4]
"""
import argparse
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
sys.path.insert(0, str(IOP_DIR))
sys.path.append(str(ROOT / "functions" / "features"))
from coords_chai import get_normalized_coords_chai  # noqa: E402
from e2e_common import RES, DET, cap_detections, gt_index, record, save  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from train_iop_kfold import build, eval_tf  # noqa: E402

PAD = 10


def crops_and_meta(img, polys, boxes, jaw):
    w, h = img.size
    xs_, ms = [], []
    for poly, b in zip(polys, boxes):
        pts = poly.tolist() if len(poly) >= 3 else [[b[0], b[1]], [b[2], b[3]]]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        box = (int(max(0, min(xs) - PAD)), int(max(0, min(ys) - PAD)), int(min(w, max(xs) + PAD)), int(min(h, max(ys) + PAD)))
        buf = io.BytesIO(); img.crop(box).save(buf, format="JPEG", quality=95); buf.seek(0)
        xs_.append(eval_tf(Image.open(buf).convert("RGB")))
        ms.append([float(v) for v in get_normalized_coords_chai(pts, (w, h), jaw)])
    return torch.stack(xs_), torch.tensor(ms, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--model_root", default=str(IOP_DIR / "model_kfold" / "proposed"),
                    help="folder holding fold{k}/best.pth (low-data runs pass their own)")
    ap.add_argument("--name", default="proposed", help="output name: e2e_{name}_fold{k}.json (+ {name}_raw)")
    ap.add_argument("--cpu", action="store_true", help="force CPU (e.g. while the GPU is busy training)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gt = gt_index()
    for k in args.folds:
        pk = RES / f"yolo_seg_preds_fold{k}.pkl"
        if not pk.exists():
            print(f"[e2e proposed fold{k}] no YOLO-seg predictions yet - skipped"); continue
        with open(pk, "rb") as fh:
            seg = pickle.load(fh)
        model = build("proposed").to(device)
        model.load_state_dict(torch.load(Path(args.model_root) / f"fold{k}" / "best.pth", map_location=device))
        model.eval()
        recs, recs_hung, recs_raw = {}, {}, {}
        for key, p in seg.items():
            v = gt[key]
            fdis = [int(f) for f in v["boxes"]]; gt_boxes = [v["boxes"][str(f)] for f in fdis]
            boxes, jaw = np.asarray(p["boxes"]), p["pred_jaw"]
            if len(boxes) == 0 or jaw is None:
                recs[key] = recs_hung[key] = recs_raw[key] = record(fdis, gt_boxes, [], [], [], None); continue
            keep = cap_detections(p["conf"])  # > 16 detections -> 16 most confident (2026-11-28)
            boxes, polys = boxes[keep], [p["polys"][i] for i in keep]
            img = Image.open(DET / v["file"]).convert("RGB")
            x, m = crops_and_meta(img, polys, boxes, jaw)
            with torch.no_grad():
                P = np.concatenate([model(x[i:i + 64].to(device), m[i:i + 64].to(device)).cpu().numpy()
                                    for i in range(0, len(x), 64)])
            for out, cls in ((recs, ordered(P, m.numpy(), jaw)), (recs_hung, hungarian(P)), (recs_raw, P.argmax(1))):
                final = [decode(jaw, c) for c in cls]
                out[key] = record(fdis, gt_boxes, boxes, final, P[np.arange(len(cls)), cls], jaw)
        save(args.name, k, recs); save(f"{args.name}_hung", k, recs_hung); save(f"{args.name}_raw", k, recs_raw)
        print(f"[e2e {args.name} fold{k}] {len(recs)} arches", flush=True)


if __name__ == "__main__":
    main()
