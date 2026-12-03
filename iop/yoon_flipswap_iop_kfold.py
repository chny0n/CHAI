"""
Yoon retraining on IOP-Compass with label-consistent horizontal flip (2026-11-29).
Identical to iop/yoon_iop_kfold.py (same folds, schedule, lr, AMP, COCO init, evaluation) except that
FlipSwapFDI (iop/yoon_flipswap_transform.py) follows RandomFlip in the training pipeline, so a flipped
image gets mirrored FDI labels - the same augmentation SAT gets in iop/sat_train_iop_kfold.py.
The first run (inherited flip without label swap) is kept in iop/backup_yoon_flipbug_20261129/.
Writes to the same places as yoon_iop_kfold.py (runs_yoon/, results/yoon_preds_*, e2e_yoon_*), so the
downstream steps (analysis, timing, robustness, AIHub) use the retrained model unchanged.
Usage: .venv/Scripts/python.exe -u iop/yoon_flipswap_iop_kfold.py [--folds 0 1 2 3 4] [--check]
"""
import argparse
import sys
from pathlib import Path

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import yoon_iop_kfold as Y  # noqa: E402
import yoon_flipswap_transform  # noqa: E402,F401  (registers FlipSwapFDI)
from yoon_flipswap_transform import swap_index  # noqa: E402
from mmengine.config import Config  # noqa: E402

_ORIG = Config.fromfile


def patch_cfg(cfg):
    pipes = [cfg.train_dataloader.dataset.pipeline] + ([cfg.train_pipeline] if "train_pipeline" in cfg else [])
    for p in pipes:
        i = [t["type"] for t in p].index("RandomFlip")
        if not (i + 1 < len(p) and p[i + 1]["type"] == "FlipSwapFDI"):
            p.insert(i + 1, dict(type="FlipSwapFDI"))
    return cfg


def patched_fromfile(*a, **kw):
    return patch_cfg(_ORIG(*a, **kw))


def check(k=0, n=6):
    """Fold-k training dataset with flip prob 1: labels must be the mirrored GT classes, boxes mirrored."""
    from mmdet.registry import DATASETS
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = patch_cfg(_ORIG(str(Y.YOON / "config.py")))
    d = cfg.train_dataloader.dataset
    d.data_root = str(Y.DET) + "/"; d.ann_file = f"coco/fold{k}_train.json"
    d.data_prefix = dict(img=""); d.metainfo = dict(classes=tuple(str(c) for c in Y.FDI32))
    for t in d.pipeline:
        if t["type"] == "RandomFlip":
            t["prob"] = 1.0
    print("pipeline:", [t["type"] for t in d.pipeline])
    ds = DATASETS.build(d)
    bad = 0
    for j in range(n):
        raw = ds.get_data_info(j)
        s = ds[j]["data_samples"]; W = s.img_shape[1]; sx = s.scale_factor[0]
        got = sorted((round(x), int(l)) for x, l in zip(s.gt_instances.bboxes.tensor[:, 0].tolist(), s.gt_instances.labels.tolist()))
        exp = sorted((round(W - b["bbox"][2] * sx), swap_index(b["bbox_label"])) for b in raw["instances"])
        ok = len(got) == len(exp) and all(abs(a[0] - e[0]) <= 2 and a[1] == e[1] for a, e in zip(got, exp))
        bad += not ok
        print(Path(raw["img_path"]).name, s.flip_direction, "OK" if ok else "MISMATCH",
              "orig", sorted(Y.FDI32[b["bbox_label"]] for b in raw["instances"])[:6],
              "-> train", sorted(Y.FDI32[l] for _, l in got)[:6])
    print("all OK" if bad == 0 else f"{bad} MISMATCH")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
        return
    Config.fromfile = staticmethod(patched_fromfile)
    for k in args.folds:
        Y.train(k)
        Y.evaluate(k)


if __name__ == "__main__":
    main()
