"""
mmdet transform for the Yoon retraining (2026-11-29): the inherited base config applies RandomFlip
(prob 0.5, horizontal) without touching the labels, so a flipped right tooth kept its right-side FDI
class and the detector could not tell 1x from 2x or 3x from 4x. FlipSwapFDI, placed right after
RandomFlip, swaps the quadrant of every label of a horizontally flipped image (11<->21, 31<->41, ...),
the same rule as flip_fdi in iop/sat_train_iop_kfold.py.
Label index i follows FDI32 = 11..18, 21..28, 31..38, 41..48, so quadrant = i // 8.
"""
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


def swap_index(i):
    return i + 8 if (i // 8) % 2 == 0 else i - 8


@TRANSFORMS.register_module()
class FlipSwapFDI(BaseTransform):
    def transform(self, results):
        if results.get("flip", False) and results.get("flip_direction") == "horizontal":
            lab = np.asarray(results["gt_bboxes_labels"])
            results["gt_bboxes_labels"] = np.array([swap_index(int(i)) for i in lab], dtype=lab.dtype)
        return results
