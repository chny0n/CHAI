"""
Speed benchmark for the Yoon et al. reproduction (Cascade R-CNN R101-FPN, config.py) before
committing to its GroupKFold training: measures seconds/iteration of the REAL training step on the
GroupKFold pool-train set (coco_dataset_cv/pool_train, from prepare_coco_groupkfold.py) for a few
settings, then extrapolates per-epoch / per-run / 10-fold wall time. Nothing about the model or its
hyperparameters changes - only the data-loading worker count and mixed precision:
  baseline      num_workers=0, fp32                (what config.py uses today)
  workers2      num_workers=2 (spawn), fp32
  workers2_amp  num_workers=2 (spawn), AmpOptimWrapper (fp16 autocast, dynamic loss scale)

Each variant runs in its own subprocess (a worker crash / OOM in one cannot take the others down)
for --iters iterations; the first --warmup iterations are discarded. Val time per epoch is
estimated from the old run's measured ~0.11 s/image (runs/20260820_133430 log) x pool_val size.
Note the old run's own train log already shows data_time ~0.06-0.07 s of ~0.38 s/iter, i.e. the
step is mostly compute-bound, so workers alone are not expected to help much.

Results: comparison/yoon/runs_bench/summary.json (+ per-variant logs). Delete runs_bench/ afterwards.

Usage:
    .venv/Scripts/python.exe comparison/yoon/benchmark_speed.py --all [--iters 400 --warmup 100]
    .venv/Scripts/python.exe comparison/yoon/benchmark_speed.py --variant baseline --iters 3 --warmup 1 --data coco_dataset_cv_smoke --device cpu  # smoke
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

YOON_DIR = Path(__file__).resolve().parent
BENCH_DIR = YOON_DIR / "runs_bench"
VARIANTS = {
    "baseline": dict(workers=0, amp=False),
    "workers2": dict(workers=2, amp=False),
    "workers2_amp": dict(workers=2, amp=True),
}
VAL_SEC_PER_IMAGE = 0.11   # measured in the old fixed-split run's val loop
EPOCHS = 40                # config.py's max_epochs (paper's schedule)


def run_variant(name, data_dir, iters, warmup, device):
    from mmengine.config import Config
    from mmengine.hooks import Hook
    from mmengine.runner import Runner

    v = VARIANTS[name]
    cfg = Config.fromfile(str(YOON_DIR / "config.py"))
    root = str(YOON_DIR / data_dir) + "/"
    cfg.train_dataloader.dataset.data_root = root
    cfg.train_dataloader.dataset.ann_file = "pool_train/annotations.json"
    cfg.train_dataloader.dataset.data_prefix = dict(img="images/")
    cfg.train_dataloader.num_workers = v["workers"]
    cfg.train_dataloader.persistent_workers = v["workers"] > 0
    cfg.val_dataloader = cfg.val_cfg = cfg.val_evaluator = None
    cfg.test_dataloader = cfg.test_cfg = cfg.test_evaluator = None
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=iters)
    cfg.param_scheduler = [dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500)]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=10 ** 9, by_epoch=False)
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=50)
    if v["amp"]:
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"
    cfg.load_from = str(YOON_DIR / cfg.load_from)
    cfg.resume = False
    cfg.work_dir = str(BENCH_DIR / name)
    if device == "cpu":
        cfg.env_cfg.cudnn_benchmark = False

    class IterTimer(Hook):
        priority = "LOWEST"

        def __init__(self):
            self.times, self.last = [], None

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            now = time.perf_counter()
            if self.last is not None:
                self.times.append(now - self.last)
            self.last = now

    timer = IterTimer()
    runner = Runner.from_cfg(cfg)
    runner.register_hook(timer)
    n_train = len(runner.train_dataloader.dataset)
    runner.train()

    steady = timer.times[max(0, warmup - 1):]
    sec_iter = sum(steady) / len(steady)
    with open(YOON_DIR / data_dir / "pool_val" / "annotations.json", encoding="utf-8") as f:
        n_val = len(json.load(f)["images"])
    iters_epoch = math.ceil(n_train / cfg.train_dataloader.batch_size)
    train_h = iters_epoch * sec_iter / 3600
    val_h = n_val * VAL_SEC_PER_IMAGE / 3600
    result = {
        "variant": name, **v, "iters_measured": len(steady), "sec_per_iter": sec_iter,
        "n_train_images": n_train, "n_val_images": n_val, "iters_per_epoch": iters_epoch,
        "train_hours_per_epoch": train_h, "val_hours_per_epoch_est": val_h,
        "days_per_run_40ep": (train_h + val_h) * EPOCHS / 24,
        "days_10fold": (train_h + val_h) * EPOCHS * 10 / 24,
    }
    (BENCH_DIR / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def run_all(args):
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in VARIANTS:
        log = BENCH_DIR / f"{name}.log"
        print(f"[{time.strftime('%H:%M:%S')}] {name} starting (log: {log})", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.run([sys.executable, "-u", __file__, "--variant", name, "--iters", str(args.iters),
                                "--warmup", str(args.warmup), "--data", args.data],
                               stdout=f, stderr=subprocess.STDOUT, cwd=str(YOON_DIR.parent.parent))
        res_path = BENCH_DIR / f"{name}.json"
        if p.returncode == 0 and res_path.exists():
            summary[name] = json.loads(res_path.read_text(encoding="utf-8"))
            r = summary[name]
            print(f"  {name}: {r['sec_per_iter']:.3f} s/iter -> {r['train_hours_per_epoch']:.2f} h train + "
                  f"{r['val_hours_per_epoch_est']:.2f} h val per epoch -> {r['days_per_run_40ep']:.1f} days/run, "
                  f"{r['days_10fold']:.0f} days for 10 folds", flush=True)
        else:
            summary[name] = {"variant": name, "failed": True, "returncode": p.returncode}
            print(f"  {name}: FAILED (code {p.returncode}) - see {log}", flush=True)
    (BENCH_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {BENCH_DIR / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--variant", choices=list(VARIANTS))
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--data", type=str, default="coco_dataset_cv")
    parser.add_argument("--device", type=str, default=None, help="cpu for a smoke test only")
    args = parser.parse_args()
    if args.all:
        run_all(args)
    elif args.variant:
        if args.device == "cpu":
            import os
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        run_variant(args.variant, args.data, args.iters, args.warmup, args.device)
    else:
        parser.error("pass --all or --variant")


if __name__ == "__main__":
    main()
