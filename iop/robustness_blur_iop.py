"""
Post hoc robustness check (2026-12-02, user request): does a light Gaussian blur before detection undo the
Gaussian-noise collapse of the YOLOv8n-seg detector? Sibling of robustness_iop.py (unchanged) with two extra inputs:
  noise_blur   the exact robustness_iop 'noise' photo (sigma 15, same per-arch seed), then Gaussian blur sigma 2 px
  clean_blur   the original photo with the same blur (checks that the blur alone costs nothing)
The blur sigma (2 px) is fixed, not tuned. Any pipeline of e2e_aihub_iop.PIPES plus mainrp_old / yoon_nms works.
Outputs: results/e2e_robust_{pipeline}_{noise_blur|clean_blur}_fold{k}.json (same format as robustness_iop.py)
Usage:  .venv/Scripts/python.exe -u iop/robustness_blur_iop.py --pipeline mainrp_old [--cpu] [--folds 0 1 2 3 4]
"""
import os
import sys
from pathlib import Path

if "--cpu" in sys.argv:  # keep the GPU free for the running chain
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv.remove("--cpu")
    import torch
    torch.cuda.is_available = lambda: False  # with no visible device it can still report True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

import robustness_iop as R  # noqa: E402

SIGMA = 2.0
_orig = R.perturb


def perturb(img, name, key):
    if name == "noise_blur":
        return cv2.GaussianBlur(_orig(img, "noise", key), (0, 0), SIGMA)
    if name == "clean_blur":
        return cv2.GaussianBlur(img, (0, 0), SIGMA)
    return _orig(img, name, key)


if __name__ == "__main__":
    pipe = sys.argv[sys.argv.index("--pipeline") + 1] if "--pipeline" in sys.argv else ""
    if pipe == "mainrp_old":
        import e2e_main_relpos_iop  # noqa: F401  registers the main pipeline in e2e_aihub_iop.PIPES
    elif pipe == "yoon_nms":
        import yoon_nms_iop  # noqa: F401
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":  # detectors hard-code device=0 (as in e2e_main_relpos_iop --cpu)
        _cls = R.A.PIPES[pipe]

        def _cpu_pipe(k, device, _cls=_cls):
            p = _cls(k, device)
            for att in ("seg", "det"):
                if hasattr(p, att):
                    _pred = getattr(p, att).predict
                    getattr(p, att).predict = lambda *a, _p=_pred, **kw: _p(*a, **{**kw, "device": "cpu"})
            return p
        R.A.PIPES[pipe] = _cpu_pipe
    R.perturb = perturb
    R.PERTS = ("noise_blur", "clean_blur")
    if "--perts" not in sys.argv:
        sys.argv += ["--perts", "noise_blur", "clean_blur"]
    R.main()
