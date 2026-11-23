"""
GroupKFold counterpart of train.py: trains the Yoon et al. reproduction (Cascade R-CNN R101-FPN,
config.py) for ONE fold of the arch-level GroupKFold split (ResNet/csv/features_groupkfold.csv),
on coco_dataset_cv/fold{k}_train, selecting the checkpoint on coco_dataset_cv/fold{k}_val.
The held-out test set is never touched here.

The model, 40-epoch schedule, LR milestones [27, 37], SGD settings and COCO-pretrained init are
config.py's (= the paper's). Only execution settings change, chosen from benchmark_speed.py /
benchmark_speed_v2.py (2026-11-13 / 11-16):
  - batch_size 4 (paper: 16), lr linearly scaled 0.0002 * 4/16 = 0.00005 (config.py scales the
    same way for its batch 2). AMP + workers 2: 10.35 img/s vs 9.13 at batch 2 (+13%); batch 8 no
    faster; two folds in parallel on the one GPU slower (8.55 img/s total).
  - AmpOptimWrapper (fp16 autocast, dynamic loss scale): ~1.7x vs fp32, losses unchanged.
  - num_workers 2 (spawn).
  - Validation (checkpoint selection only, bbox mAP@50 as in config.py) every 5 epochs up to
    epoch 25, then every epoch from 26 on (the window around/after the first LR decay at 27,
    where the best checkpoint is expected): 19 instead of 40 val passes, ~1.5 days saved over 10 folds.
Resume: like train.py, a real in-progress checkpoint in the fold's work_dir is resumed from;
otherwise training starts from the COCO-pretrained weights. A done.txt marker (with the best
checkpoint's path) is written after the last epoch.

Usage:
    .venv/Scripts/python.exe comparison/yoon/train_groupkfold.py --fold 0
"""
import argparse
import glob
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner, find_latest_checkpoint
import mmengine.runner.runner as _rr

YOON_DIR = Path(__file__).resolve().parent
DATA_DIR = YOON_DIR / "coco_dataset_cv"
RUNS_DIR = YOON_DIR / "runs_cv"
PAPER_LR, PAPER_BATCH = 0.0002, 16
BATCH = 4

# mmengine's env logging runs MSVC's `cl` and decodes its Korean output as cp949, which raises
# UnicodeDecodeError when cl is on PATH. It is logging only - fall back to a stub on that error.
_orig_collect = _rr.collect_env


def _safe_collect():
    try:
        return _orig_collect()
    except UnicodeDecodeError:
        return {"note": "collect_env skipped (cp949 decode error from MSVC probe)"}


_rr.collect_env = _safe_collect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--max_epochs", type=int, default=None, help="Smoke-test only.")
    ap.add_argument("--work_suffix", type=str, default="", help="Smoke-test only.")
    ap.add_argument("--split_prefix", type=str, default="fold", help="Smoke-test only (e.g. smoke_fold).")
    args = ap.parse_args()
    k = args.fold
    sp = args.split_prefix

    cfg = Config.fromfile(str(YOON_DIR / "config.py"))
    work_dir = RUNS_DIR / f"fold{k}{args.work_suffix}"
    cfg.work_dir = str(work_dir)
    root = str(DATA_DIR) + "/"

    cfg.train_dataloader.batch_size = BATCH
    cfg.train_dataloader.num_workers = 2
    cfg.train_dataloader.persistent_workers = True
    cfg.train_dataloader.dataset.data_root = root
    cfg.train_dataloader.dataset.ann_file = f"{sp}{k}_train/annotations.json"
    cfg.train_dataloader.dataset.data_prefix = dict(img="images/")

    cfg.val_dataloader.num_workers = 2
    cfg.val_dataloader.persistent_workers = True
    cfg.val_dataloader.dataset.data_root = root
    cfg.val_dataloader.dataset.ann_file = f"{sp}{k}_val/annotations.json"
    cfg.val_dataloader.dataset.data_prefix = dict(img="images/")
    cfg.val_evaluator.ann_file = str(DATA_DIR / f"{sp}{k}_val" / "annotations.json")
    # test set is evaluated separately after all folds; keep it out of training entirely
    cfg.test_dataloader = cfg.test_cfg = cfg.test_evaluator = None

    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.loss_scale = "dynamic"
    cfg.optim_wrapper.optimizer.lr = PAPER_LR * BATCH / PAPER_BATCH

    max_epochs = args.max_epochs or cfg.train_cfg.max_epochs
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=5,
                         dynamic_intervals=[(26, 1)])
    cfg.load_from = str(YOON_DIR / cfg.load_from)

    latest = find_latest_checkpoint(cfg.work_dir)
    if latest is not None:
        print(f"Found in-progress checkpoint {latest} - resuming from it.")
        cfg.resume = True
        cfg.load_from = None
    else:
        print("No in-progress checkpoint - starting from the COCO-pretrained weights.")
        cfg.resume = False

    print(f"=== Yoon GroupKFold fold {k} | batch {BATCH} | lr {cfg.optim_wrapper.optimizer.lr} | AMP ===")
    runner = Runner.from_cfg(cfg)
    runner.train()

    best = sorted(glob.glob(str(work_dir / "best_*.pth")))
    (work_dir / "done.txt").write_text((best[-1] if best else "no best_*.pth found") + "\n", encoding="utf-8")
    print(f"Fold {k} done. Best checkpoint: {best[-1] if best else None}")


if __name__ == "__main__":
    main()
