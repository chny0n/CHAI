# CHAI: Anatomically Ordered Tooth Numbering in Occlusal Intraoral Photographs

Code accompanying the manuscript *Anatomically Ordered Tooth Numbering for Incomplete Dental Arches in Intraoral Photographs*.

The pipeline numbers every tooth in an occlusal intraoral photograph with its FDI number:

1. **Detection**: YOLOv8n-seg segments the teeth.
2. **Jaw inference**: a parabola fitted to the mask centroids decides whether the arch is upper or lower.
3. **Numbering**: a ResNet18 classifier scores each tooth crop together with its position within the arch, over 16 position classes shared by both jaws.
4. **Gap model**: a gradient-boosting pair model predicts the number of empty positions between neighboring teeth.
5. **Ordered assignment**: a dynamic program assigns the numbers along the anatomical order of the arch, combining both predictions. Duplicated numbers cannot occur.

No dataset images, labels, per-image predictions or trained weights are included in this repository.

## Repository layout

| Path | Content |
|---|---|
| `iop/` | **Everything used in the paper**: data preparation, training, end-to-end evaluation, comparison methods, analyses |
| `figures/` | Scripts that select examples and draw the paper figures |
| `web_iop/`, `server_iop.py` | Local web viewer for inspecting predictions |
| `ResNet/`, `ViT/`, `Transformer/`, `YOLO/`, `functions/`, `comparison/` | Earlier experiments on AIHub data, kept for reference and not used in the paper |

### Main scripts in `iop/`

| Step | Script |
|---|---|
| Dataset paths | `data_paths.py` (set `CHAI_DATA_ROOT`) |
| IOP-Compass preparation and patient-level folds | `build_iop_dataset.py`, `prepare_iop_detection_data.py` |
| Tooth segmentation, per fold | `yolo_seg_iop_kfold.py` |
| Numbering model, per fold | `train_iop_archctx.py --variants relpos` |
| End-to-end evaluation of the proposed pipeline | `e2e_main_relpos_iop.py` |
| Comparison methods | `ghorbani_iop_kfold.py` (Ghorbani et al.), `yoon_iop_kfold.py` and `yoon_nms_iop.py` (Yoon et al.), `sat_train_iop_kfold.py` and `e2e_sat_iop.py` (Nguyen et al., SegmentAnyTooth) |
| External test on AIHub | `e2e_aihub_iop.py`, `analyze_e2e_aihub_d6_iop.py` |
| Tables, statistics and bootstrap | `analyze_e2e_iop.py` |
| Robustness, timing, low-data | `robustness_iop.py`, `robustness_blur_iop.py`, `timing_iop.py`, `lowdata_relpos_iop.py` |

Each script starts with a docstring that describes its inputs, outputs and usage.

## Data

The datasets are not redistributed here and must be obtained from their providers.

- **IOP-Compass** (version 3): public clinical intraoral photographs with FDI tooth masks, CC BY-NC-SA 4.0.
- **AIHub Oral Cavity Image Synthetic Data**: available from [AI-Hub](https://www.aihub.or.kr) on application. It is used only as an external test set.

Place the data under one root folder and point `CHAI_DATA_ROOT` to it. The expected layout is described in `iop/data_paths.py`.

## Environment

Experiments were run with Python 3.10 on Windows with one NVIDIA GeForce RTX 4070 Ti, using:

- PyTorch 2.5.1 (CUDA 12.1) and torchvision 0.20.1
- Ultralytics 8.4.91
- scikit-learn 1.7.2, SciPy 1.15.3, NumPy 2.2.6, OpenCV, Pillow
- MMDetection 3.3.0, MMCV 2.1.0, MMEngine 0.10.7, for Yoon et al. only

## Citation

The citation will be added after publication.
