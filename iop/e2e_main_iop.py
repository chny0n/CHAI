"""
Final main model end to end (2026-12-01, decision A-2): archgap numbering model (train_iop_archgap.py) +
pair-gap term in the anatomically ordered DP (gap_decoder_iop.gap_ordered, geometric HistGB pair model fit on
each fold's TRAINING patients), w = 1.0 chosen on the VALIDATION patients (val_select_main_iop.py).
The detector is selectable (decision A-1): 'old' = iop/runs_yolo_seg, 'aug' = iop/runs_yolo_seg_aug.

Pipelines registered into e2e_aihub_iop.PIPES (no production file is edited):
  main_old, main_aug   outputs, in order: ''      ordered + gap term (w=1.0)  <- the main model
                                          '_w0'   ordered assignment only (ablation)
                                          '_hung' Hungarian assignment (ablation)
                                          '_raw'  independent argmax (ablation)

Usage:
  IOP-Compass test folds, end to end (same scoring as e2e_* of the other pipelines):
    .venv/Scripts/python.exe -u iop/e2e_main_iop.py iop --det aug [--folds 0 1 2 3 4] [--limit N] [--cpu]
      -> results/e2e_main_aug{,_w0,_hung,_raw}_fold{k}.json
  Any script that takes --pipeline from e2e_aihub_iop.PIPES (AIHub e2e, robustness, timing):
    .venv/Scripts/python.exe -u iop/e2e_main_iop.py run e2e_aihub_iop --pipeline main_aug
    .venv/Scripts/python.exe -u iop/e2e_main_iop.py run robustness_iop --pipeline main_aug
    .venv/Scripts/python.exe -u iop/e2e_main_iop.py run timing_iop --pipelines main_aug
  Smoke (CPU, 3 arches of fold 0, nothing saved):
    .venv/Scripts/python.exe -u iop/e2e_main_iop.py smoke --det old
"""
import importlib
import sys
from pathlib import Path

import numpy as np

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_archgap  # noqa: E402,F401  (patches train_iop_archctx: ArchModel -> ArchGapModel, rel_features -> +gap features)
import e2e_aihub_iop as A  # noqa: E402
from e2e_common import RES, DET, gt_index, record, save  # noqa: E402

W_MAIN = 1.0
DET_DIRS = {"old": "runs_yolo_seg", "aug": "runs_yolo_seg_aug"}
_gap_models = {}


def gap_model(k):
    """pair-gap model of fold k, fit on the fold's training patients (deterministic, cached per process)"""
    if k not in _gap_models:
        import train_iop_kfold as T
        from gap_decoder_iop import train_gap_model
        tr, _, _ = T.split_fold(T.load_rows(), k)
        _gap_models[k] = train_gap_model(tr)[0]
    return _gap_models[k]


class _Main(A.ArchCtx):
    names = ("", "_w0", "_hung", "_raw")
    variant = "archgap"
    det = None

    def __init__(self, k, device):
        super().__init__(k, device)
        from ultralytics import YOLO
        self.seg = YOLO(str(IOP_DIR / DET_DIRS[self.det] / f"fold{k}" / "weights" / "best.pt"))
        self.gm = gap_model(k)

    def __call__(self, img, fdis, gt_boxes, view=None):
        from evaluate_iop_kfold import hungarian, decode
        from decoder_variants_iop import ordered
        from gap_decoder_iop import pair_features, gap_ordered
        d = self.detect(img)
        if d is None:
            rec = record(fdis, gt_boxes, [], [], [], None)
            return [rec] * len(self.names)
        boxes, jaw, x, m = d
        P = self.number(self.model, x, m, jaw)
        coords = m.numpy()
        if len(coords) >= 2:
            _, Fp = pair_features(coords[:, :4].astype(float), jaw)
            gl = np.log(np.clip(self.gm.predict_proba(Fp), 1e-6, 1))
            main = gap_ordered(P, coords[:, :4].astype(float), jaw, gl, W_MAIN)
        else:
            main = P.argmax(1)
        return [record(fdis, gt_boxes, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
                for cls in (main, ordered(P, coords, jaw), hungarian(P), P.argmax(1))]


class MainOld(_Main):
    det = "old"


class MainAug(_Main):
    det = "aug"


A.PIPES.update({"main_old": MainOld, "main_aug": MainAug})


def iop_e2e(det, folds, limit, cpu):
    import csv
    import cv2
    import torch
    from prepare_iop_detection_data import split_patients
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    with open(IOP_DIR / "csv" / "features_iop.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = gt_index()
    name = f"main_{det}"
    for k in folds:
        if not limit and all((RES / f"e2e_{name}{s}_fold{k}.json").exists() for s in _Main.names):
            print(f"[e2e {name} fold{k}] exists - skipped", flush=True); continue
        _, _, te = split_patients(rows, k)
        keys = [key for key in gt if key.split("|")[0] in te][:limit]
        pipe = A.PIPES[name](k, device)
        if cpu:  # ArchCtx.detect hard-codes device=0 for the detector
            _pred = pipe.seg.predict
            pipe.seg.predict = lambda *a, **kw: _pred(*a, **{**kw, "device": "cpu"})
        outs = [dict() for _ in _Main.names]
        for key in keys:
            v = gt[key]
            fdis = [int(x) for x in v["boxes"]]; gb = [v["boxes"][str(x)] for x in fdis]
            for o, rec in zip(outs, pipe(cv2.imread(str(DET / v["file"])), fdis, gb, view=key.split("|")[1])):
                o[key] = rec
        acc = [np.mean([a == b for r in o.values() for a, b in zip(r["gt"], r["pred"])]) for o in outs]
        em = [np.mean([r["gt"] == r["pred"] for r in o.values()]) for o in outs]
        print(f"[e2e {name} fold{k}] {len(keys)} arches | " + "  ".join(
            f"{s or 'main'} acc {a * 100:.2f} EM {e * 100:.2f}" for s, a, e in zip(_Main.names, acc, em)), flush=True)
        if not limit:
            for s, o in zip(_Main.names, outs):
                save(f"{name}{s}", k, o)


def main():
    import argparse
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        target = sys.argv[2]
        sys.argv = [target + ".py"] + sys.argv[3:]
        mod = importlib.import_module(target)
        if target == "timing_iop":
            orig = mod.modules
            mod.modules = lambda name, pipe: [pipe.seg.model, pipe.model] if name.startswith("main_") else orig(name, pipe)
        mod.main(); return
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["iop", "smoke"])
    ap.add_argument("--det", choices=list(DET_DIRS), required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.mode == "smoke":
        return iop_e2e(args.det, [0], 3, True)
    iop_e2e(args.det, args.folds, args.limit, args.cpu)


if __name__ == "__main__":
    main()
