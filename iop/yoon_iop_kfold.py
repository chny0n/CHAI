"""
Yoon et al. reimplementation (Cascade R-CNN R101-FPN, comparison/yoon/config.py) on IOP-Compass,
same 5 patient-level folds and validation patients as iop/train_iop_kfold.py.
Only the class set changes: 32 FDI classes (11-18 ... 41-48) in all three cascade stages. Schedule,
SGD settings, COCO-pretrained init, batch 4 + linearly scaled lr, AMP and the validation schedule are
those of comparison/yoon/train_groupkfold.py. Per-tooth predictions are used uncorrected, as in Yoon.
Evaluation (conditional on GT teeth and jaw): detections with score >= 0.25 are matched to GT boxes by
best-IoU (>= 0.5); the matched detection's class is the predicted FDI; unmatched GT teeth -> 0.

Outputs: iop/runs_yoon/fold{k}/ (mmengine work dir, best_*.pth, done.txt)
         iop/results/yoon_preds_fold{k}.json  {row_id: predicted FDI (0 = undetected)}

Usage:
    .venv/Scripts/python.exe -u iop/yoon_iop_kfold.py --folds 0 1 2 3 4
"""
import argparse
import glob
import json
import sys
from pathlib import Path

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
YOON = ROOT / "comparison" / "yoon"
DET = IOP_DIR / "det_data"
RUNS = IOP_DIR / "runs_yoon"
RES = IOP_DIR / "results"
sys.path.insert(0, str(IOP_DIR))
from prepare_iop_detection_data import FDI32  # noqa: E402

CONF_THRESHOLD, BATCH, PAPER_LR, PAPER_BATCH = 0.25, 4, 0.0002, 16


def train(k):
    from mmengine.config import Config
    from mmengine.runner import Runner, find_latest_checkpoint
    import mmengine.runner.runner as _rr
    orig = _rr.collect_env

    def safe():
        try:
            return orig()
        except UnicodeDecodeError:
            return {"note": "collect_env skipped"}
    _rr.collect_env = safe

    wd = RUNS / f"fold{k}"
    if (wd / "done.txt").exists():
        return
    cfg = Config.fromfile(str(YOON / "config.py"))
    cfg.work_dir = str(wd)
    classes = tuple(str(c) for c in FDI32)
    for head in cfg.model.roi_head.bbox_head:
        head.num_classes = len(classes)
    for dl, split in ((cfg.train_dataloader, "train"), (cfg.val_dataloader, "val")):
        dl.dataset.data_root = str(DET) + "/"
        dl.dataset.ann_file = f"coco/fold{k}_{split}.json"
        dl.dataset.data_prefix = dict(img="")
        dl.dataset.metainfo = dict(classes=classes)
        dl.num_workers = 2; dl.persistent_workers = True
    cfg.train_dataloader.batch_size = BATCH
    cfg.val_evaluator.ann_file = str(DET / "coco" / f"fold{k}_val.json")
    cfg.test_dataloader = cfg.test_cfg = cfg.test_evaluator = None
    cfg.optim_wrapper.type = "AmpOptimWrapper"; cfg.optim_wrapper.loss_scale = "dynamic"
    cfg.optim_wrapper.optimizer.lr = PAPER_LR * BATCH / PAPER_BATCH
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=cfg.train_cfg.max_epochs, val_interval=5,
                         dynamic_intervals=[(26, 1)])
    cfg.load_from = str(YOON / "cascade_rcnn_r101_fpn_1x_coco_20200317-0b6a2fbf.pth")
    latest = find_latest_checkpoint(cfg.work_dir)
    cfg.resume = latest is not None
    if latest is not None:
        cfg.load_from = None
    print(f"=== IOP yoon fold {k} | {'resume ' + latest if latest else 'from COCO weights'} ===", flush=True)
    Runner.from_cfg(cfg).train()
    best = sorted(glob.glob(str(wd / "best_*.pth")))
    (wd / "done.txt").write_text((best[-1] if best else "none") + "\n", encoding="utf-8")


def evaluate(k):
    out = RES / f"yoon_preds_fold{k}.json"
    if out.exists():
        return
    from mmdet.apis import init_detector, inference_detector
    sys.path.insert(0, str(ROOT / "comparison" / "ghorbani"))
    from evaluate import match_detections_to_gt
    wd = RUNS / f"fold{k}"
    best = sorted(glob.glob(str(wd / "best_*.pth")))[-1]
    from mmengine.config import Config
    import copy
    cfg = Config.fromfile(str(wd / "config.py") if (wd / "config.py").exists() else
                          sorted(glob.glob(str(wd / "*" / "vis_data" / "config.py")))[-1])
    if cfg.get("test_dataloader") is None:  # training set it to None (2026-11-29 fix): inference uses the val pipeline
        cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
        cfg.test_dataloader.dataset.pipeline = [t for t in cfg.test_dataloader.dataset.pipeline if t["type"] != "LoadAnnotations"]
    model = init_detector(cfg, best, device="cuda:0")
    test = json.loads((DET / "coco" / f"fold{k}_test.json").read_text(encoding="utf-8"))
    gt = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
    by_file = {v["file"]: v for v in gt.values()}
    from e2e_common import record, save
    key_of = {v["file"]: k2 for k2, v in gt.items()}
    preds, e2e = {}, {}
    for im in test["images"]:
        v = by_file[im["file_name"]]
        res = inference_detector(model, str(DET / im["file_name"])).pred_instances
        keep = (res.scores >= CONF_THRESHOLD).cpu().numpy()
        boxes = res.bboxes.cpu().numpy()[keep].tolist(); labels = res.labels.cpu().numpy()[keep]
        scores = res.scores.cpu().numpy()[keep]
        fdis = [int(f) for f in v["boxes"]]
        matched, _, _ = match_detections_to_gt(boxes, [v["boxes"][str(f)] for f in fdis])
        dog = {g: d for d, g in matched}
        for gi, f in enumerate(fdis):
            preds[v["row_ids"][str(f)]] = int(FDI32[int(labels[dog[gi]])]) if gi in dog else 0
        # end-to-end record (iop/e2e_common.py): Yoon predicts the full FDI class directly, so its
        # jaw is implicit; pred_jaw = majority jaw of its labels (diagnostic only)
        final = [int(FDI32[int(c)]) for c in labels]
        pj = (("upper" if sum(f // 10 in (1, 2) for f in final) >= len(final) / 2 else "lower") if final else None)
        e2e[key_of[im["file_name"]]] = record(fdis, [v["boxes"][str(f)] for f in fdis], boxes, final, scores, pj)
    RES.mkdir(exist_ok=True)
    save("yoon", k, e2e)
    out.write_text(json.dumps(preds), encoding="utf-8")
    print(f"[IOP yoon fold{k}] evaluated {len(preds)} test teeth", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    for k in args.folds:
        train(k)
        evaluate(k)


if __name__ == "__main__":
    main()
