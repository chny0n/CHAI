"""
Second speed benchmark for the Yoon et al. reproduction (follows benchmark_speed.py, whose best
setting was workers=2 + AMP at batch 2: 0.219 s/iter). Looks for further wall-time savings that
leave the paper's algorithm untouched (same model, same 40-epoch schedule, same optimizer):

  amp_b4      AMP, batch 4, lr linearly scaled (0.0002 * 4/16)  - closer to the paper's batch 16
  amp_b8      AMP, batch 8, lr 0.0002 * 8/16                     - may OOM on 12 GB; reported if so
  amp_b2_x2   two AMP batch-2 runs at the same time on the one GPU (would allow 2 folds in parallel)

Throughput is compared in images/second (batch / s_per_iter, x2 for the parallel case), since
s/iter alone is not comparable across batch sizes. Results -> comparison/yoon/runs_bench_v2/.

Usage:
    .venv/Scripts/python.exe comparison/yoon/benchmark_speed_v2.py --all
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

YOON_DIR = Path(__file__).resolve().parent
BENCH_DIR = YOON_DIR / "runs_bench_v2"
PAPER_LR, PAPER_BATCH = 0.0002, 16
VAL_SEC_PER_IMAGE = 0.11
EPOCHS = 40


def run_single(tag, batch, iters, warmup, data_dir):
    import torch
    from mmengine.config import Config
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    import mmengine.runner.runner as _rr

    # mmengine's env logging runs `cl` and decodes its Korean output as cp949 -> UnicodeDecodeError
    # when MSVC is on PATH (it is in the VS Code shell). Env logging only; skip it on failure.
    _orig_collect = _rr.collect_env

    def _safe_collect():
        try:
            return _orig_collect()
        except UnicodeDecodeError:
            return {"note": "collect_env skipped (cp949 decode error from MSVC probe)"}
    _rr.collect_env = _safe_collect

    cfg =Config.fromfile(str(YOON_DIR / "config.py"))
    cfg.train_dataloader.dataset.data_root = str(YOON_DIR / data_dir) + "/"
    cfg.train_dataloader.dataset.ann_file = "pool_train/annotations.json"
    cfg.train_dataloader.dataset.data_prefix = dict(img="images/")
    cfg.train_dataloader.batch_size = batch
    cfg.train_dataloader.num_workers = 2
    cfg.train_dataloader.persistent_workers = True
    cfg.val_dataloader = cfg.val_cfg = cfg.val_evaluator = None
    cfg.test_dataloader = cfg.test_cfg = cfg.test_evaluator = None
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=iters)
    cfg.param_scheduler = [dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500)]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=10 ** 9, by_epoch=False,
                                        save_last=False)
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=50)
    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.loss_scale = "dynamic"
    cfg.optim_wrapper.optimizer.lr = PAPER_LR * batch / PAPER_BATCH
    cfg.load_from = str(YOON_DIR / cfg.load_from)
    cfg.resume = False
    cfg.work_dir = str(BENCH_DIR / tag)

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
    res = {"tag": tag, "batch": batch, "sec_per_iter": sec_iter, "img_per_sec": batch / sec_iter,
           "max_mem_gb": torch.cuda.max_memory_allocated() / 1024 ** 3, "n_train_images": n_train}
    (BENCH_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def launch(tag, batch, args):
    log = open(BENCH_DIR / f"{tag}.log", "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-u", __file__, "--single", tag, "--batch", str(batch),
                             "--iters", str(args.iters), "--warmup", str(args.warmup), "--data", args.data],
                            stdout=log, stderr=subprocess.STDOUT, cwd=str(YOON_DIR.parent.parent))


def read(tag):
    p = BENCH_DIR / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_all(args):
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with open(YOON_DIR / args.data / "pool_val" / "annotations.json", encoding="utf-8") as f:
        n_val = len(json.load(f)["images"])
    val_h = n_val * VAL_SEC_PER_IMAGE / 3600
    summary = {"reference_amp_b2": {"sec_per_iter": 0.219, "img_per_sec": 2 / 0.219}}

    for tag, batch in (("amp_b4", 4), ("amp_b8", 8)):
        print(f"[{time.strftime('%H:%M:%S')}] {tag} starting", flush=True)
        p = launch(tag, batch, args)
        p.wait()
        summary[tag] = read(tag) or {"failed": True, "returncode": p.returncode}

    print(f"[{time.strftime('%H:%M:%S')}] amp_b2_x2 starting (two runs at once)", flush=True)
    ps = [launch(f"amp_b2_par{i}", 2, args) for i in (0, 1)]
    for p in ps:
        p.wait()
    par = [read(f"amp_b2_par{i}") for i in (0, 1)]
    if all(par):
        summary["amp_b2_x2"] = {"sec_per_iter_each": [r["sec_per_iter"] for r in par],
                                "img_per_sec": sum(r["img_per_sec"] for r in par),
                                "max_mem_gb_each": [r["max_mem_gb"] for r in par]}
    else:
        summary["amp_b2_x2"] = {"failed": True, "returncodes": [p.returncode for p in ps]}

    n_train = next((r["n_train_images"] for r in par if r), None) or 57931
    for k, r in summary.items():
        if r.get("img_per_sec"):
            train_h = n_train / r["img_per_sec"] / 3600
            n_par = 2 if k == "amp_b2_x2" else 1
            # parallel case: val of the two runs also overlaps, assume it splits the same way
            r["train_hours_per_epoch_total"] = train_h
            r["days_10fold"] = (train_h + val_h * (1.0 if n_par == 1 else 1.0)) * EPOCHS * 10 / 24
    (BENCH_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, r in summary.items():
        print(k, json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--single", type=str)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=80)
    ap.add_argument("--data", type=str, default="coco_dataset_cv")
    args = ap.parse_args()
    if args.all:
        run_all(args)
    elif args.single:
        run_single(args.single, args.batch, args.iters, args.warmup, args.data)
    else:
        ap.error("pass --all or --single")


if __name__ == "__main__":
    main()
