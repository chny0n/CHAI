"""
END-TO-END external test on AIHub (synthetic, Table III) with the IOP-Compass fold models of all three
pipelines; photo in -> FDI numbers out, each pipeline with its own detector and its own jaw inference,
exactly as on IOP-Compass (iop/e2e_proposed_iop.py, iop/e2e_ghorbani_iop.py, iop/yoon_iop_kfold.py).
No AIHub image is used for training or selection.

  proposed  fold-k YOLOv8-seg (iop/runs_yolo_seg) -> parabola jaw on mask centroids -> crops (pad 10,
            JPEG q95) + coords -> fold-k numbering model -> anatomically ordered assignment
            (also writes _hung and _raw for the decoder ablation)
  ghorbani  fold-k class-agnostic YOLOv8n (iop/runs_ghorbani) + 32-class classifier -> parabola jaw on
            box centres (vote fallback below 3 detections) -> Ghorbani per-half greedy resolve
  yoon      fold-k Cascade R-CNN (iop/runs_yoon), 32 FDI classes, uncorrected, score >= 0.25
  sat       SegmentAnyTooth published weights (same model for every fold), GT view given
  sat_iop   SegmentAnyTooth numbering stage re-trained per fold on IOP-Compass, GT view given

GT: AIHub labels_json polygons -> pixel boxes (teeth 1-6 only). Scoring is the shared e2e rule of
iop/e2e_common.py; a 7/8 assigned to an annotated tooth is simply wrong (user decision 2026-11-26);
detections of unannotated teeth are false positives, reported separately.
Arch set and keys follow ResNet/csv/features_groupkfold.csv ("split|image|jaw", 71,520 arches);
--subset test restricts to its 7,152 grouped-test images.

Outputs: iop/results/e2e_aihub_{pipeline}[_hung|_raw]_fold{k}.json
         iop/results/aihub_complexity.json  {key: Class 1/2/3}  (for the Class II+III row)
Resumable: a fold whose output exists is skipped; partial progress is checkpointed every 5,000 arches.

Each pipeline object is called as pipe(img_bgr, gt_fdis, gt_boxes, view=jaw) -> list of records (only
SAT uses the view: it needs it as an input), so
iop/robustness_iop.py reuses them on perturbed IOP-Compass photographs.

Usage:  .venv/Scripts/python.exe -u iop/e2e_aihub_iop.py --pipeline proposed [--folds 0 1 2 3 4]
        [--subset all|test] [--limit N  (smoke test, writes e2e_aihub_smoke_*)]
"""
import argparse
import csv
import glob
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IOP_DIR = Path(__file__).resolve().parent
ROOT = IOP_DIR.parent
CSV = ROOT / "ResNet" / "csv" / "features_groupkfold.csv"
sys.path.insert(0, str(IOP_DIR))
from data_paths import AIHUB  # noqa: E402
from e2e_common import RES, record, save, ghorbani_resolve, ghorbani_infer_jaw, FDI_TO_IDX, FDI32  # noqa: E402
from evaluate_iop_jaw_parabola import classify  # noqa: E402

CKPT_EVERY = 5000


def arch_list(subset):
    keys = {}
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if subset == "test" and r["cv_role"] != "test":
                continue
            keys[f"{r['orig_split']}|{r['image_name']}|{r['jaw']}"] = None
    return list(keys)


def load_gt(key):
    split, image, jaw = key.split("|")
    js = json.loads((AIHUB / split / "labels_json" / jaw / (image[:-4] + ".json")).read_text(encoding="utf-8"))
    fdis, boxes = [], []
    for t in js.get("tooth", []):
        n, seg = t.get("teeth_num"), t.get("segmentation") or []
        if n not in FDI_TO_IDX or not seg:
            continue
        xs = [p[0] for p in seg]; ys = [p[1] for p in seg]
        fdis.append(int(n)); boxes.append([float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))])
    return fdis, boxes, AIHUB / split / "images" / jaw / image


def write_complexity():
    out = RES / "aihub_complexity.json"
    if out.exists():
        return
    info = json.loads((AIHUB / "metadata.json").read_text(encoding="utf-8"))["info"]
    by_img = {}
    for i in info:
        parts = i["image_filepath"].split("/")  # images/{view}/{id}/{name}
        if parts[1] in ("upper", "lower"):
            by_img[(parts[-1], parts[1])] = int(i["complexity"])
    cx = {k: by_img.get((k.split("|")[1], k.split("|")[2])) for k in arch_list("all")}
    RES.mkdir(exist_ok=True)
    out.write_text(json.dumps(cx), encoding="utf-8")
    print(f"complexity labels: {sum(v is not None for v in cx.values())}/{len(cx)} arches", flush=True)


# ---------------------------------------------------------------- pipelines
class Proposed:
    names = ("", "_hung", "_raw")

    def __init__(self, k, device):
        import torch
        from ultralytics import YOLO
        from train_iop_kfold import build
        self.torch, self.device = torch, device
        self.seg = YOLO(str(IOP_DIR / "runs_yolo_seg" / f"fold{k}" / "weights" / "best.pt"))
        self.model = build("proposed").to(device)
        self.model.load_state_dict(torch.load(IOP_DIR / "model_kfold" / "proposed" / f"fold{k}" / "best.pth", map_location=device))
        self.model.eval()

    def __call__(self, img, fdis, gt_boxes, view=None):
        from PIL import Image
        from e2e_proposed_iop import crops_and_meta
        from evaluate_iop_kfold import hungarian, decode
        from decoder_variants_iop import ordered
        r = self.seg.predict(img, imgsz=640, device=0, verbose=False, retina_masks=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        polys = [p.astype(np.float32) for p in r.masks.xy] if r.masks is not None else []
        cents = [p.mean(0) if len(p) else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for p, b in zip(polys, boxes)]
        jaw = classify([c[0] for c in cents], [c[1] for c in cents]) if cents else None
        if len(boxes) == 0 or jaw is None:
            rec = record(fdis, gt_boxes, [], [], [], None)
            return [rec, rec, rec]
        from e2e_common import cap_detections
        keep = cap_detections(r.boxes.conf.cpu().numpy())  # > 16 detections -> 16 most confident (2026-11-28)
        boxes, polys = boxes[keep], [polys[i] for i in keep]
        x, m = crops_and_meta(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])), polys, boxes, jaw)
        with self.torch.no_grad():
            P = self.model(x.to(self.device), m.to(self.device)).cpu().numpy()
        out = []
        for cls in (ordered(P, m.numpy(), jaw), hungarian(P), P.argmax(1)):
            out.append(record(fdis, gt_boxes, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw))
        return out


class Ghorbani:
    names = ("",)

    def __init__(self, k, device):
        import torch
        from ultralytics import YOLO
        import ghorbani_iop_kfold as G
        self.G, self.device = G, device
        self.det = YOLO(str(G.RUNS / f"det_fold{k}" / "weights" / "best.pt"))
        self.cls = G.build_cls(device)
        self.cls.load_state_dict(torch.load(G.MODELS / f"fold{k}" / "classify_best.pth", map_location=device)); self.cls.eval()

    def __call__(self, img, fdis, gt_boxes, view=None):
        G = self.G
        r = self.det.predict(img, conf=G.CONF_THRESHOLD, verbose=False, device=0)[0]
        boxes = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
        if not boxes:
            return [record(fdis, gt_boxes, [], [], [], None)]
        probs = np.asarray(G.crop_and_classify(img, boxes, self.cls, self.device, G.eval_tf))
        jaw = classify([(b[0] + b[2]) / 2 for b in boxes], [(b[1] + b[3]) / 2 for b in boxes]) or ghorbani_infer_jaw(probs)
        final = ghorbani_resolve(boxes, probs, jaw)
        conf = [probs[i, FDI_TO_IDX[int(f)]] for i, f in enumerate(final)]
        return [record(fdis, gt_boxes, boxes, final, conf, jaw)]


class YoonDet:
    names = ("",)

    def __init__(self, k, device):
        from mmdet.apis import init_detector, inference_detector
        self.infer = inference_detector
        wd = IOP_DIR / "runs_yoon" / f"fold{k}"
        best = sorted(glob.glob(str(wd / "best_*.pth")))[-1]
        cfg = str(wd / "config.py") if (wd / "config.py").exists() else sorted(glob.glob(str(wd / "*" / "vis_data" / "config.py")))[-1]
        # 2026-11-30 fix (same as yoon_iop_kfold.evaluate): training saves test_dataloader = None, which
        # init_detector needs -> inference uses the val pipeline without LoadAnnotations
        import copy
        from mmengine.config import Config
        cfg = Config.fromfile(cfg)
        if cfg.get("test_dataloader") is None:
            cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
            cfg.test_dataloader.dataset.pipeline = [t for t in cfg.test_dataloader.dataset.pipeline if t["type"] != "LoadAnnotations"]
        self.model = init_detector(cfg, best, device="cuda:0")

    def __call__(self, img, fdis, gt_boxes, view=None):
        res = self.infer(self.model, img).pred_instances
        keep = (res.scores >= 0.25).cpu().numpy()
        boxes = res.bboxes.cpu().numpy()[keep].tolist(); labels = res.labels.cpu().numpy()[keep]
        scores = res.scores.cpu().numpy()[keep]
        final = [int(FDI32[int(c)]) for c in labels]
        pj = ("upper" if sum(f // 10 in (1, 2) for f in final) >= len(final) / 2 else "lower") if final else None
        return [record(fdis, gt_boxes, boxes, final, scores, pj)]


class SATDet:
    """SegmentAnyTooth with its published weights (fold-independent, no retraining). Its FDI labels come
    from the view-specific YOLO11 detector; SAM only refines masks, so only the YOLO stage is run, as in
    segmentanytooth.predict (default ultralytics settings, no duplicate resolution). SAT needs the view
    as input: the GT jaw is given (favours SAT). See iop/e2e_sat_iop.py."""
    names = ("",)
    WEIGHTS = ROOT / "comparison" / "sat_repo" / "weight"

    def __init__(self, k, device):
        from ultralytics import YOLO
        self.yolo = {v: YOLO(str(self.WEIGHTS / f"segmentanytooth_yolo11_{v}.pt")) for v in ("upper", "lower")}
        self.model = None

    def __call__(self, img, fdis, gt_boxes, view=None):
        r = self.yolo[view].predict(img, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return [record(fdis, gt_boxes, [], [], [], None)]
        boxes = r.boxes.xyxy.cpu().numpy()
        final = [int(r.names[int(c)][-2:]) for c in r.boxes.cls.cpu().numpy()]
        return [record(fdis, gt_boxes, boxes, final, r.boxes.conf.cpu().numpy(), view)]


class SATRetrained(SATDet):
    """SAT re-trained on the fold-k IOP-Compass training patients (iop/sat_train_iop_kfold.py)."""

    def __init__(self, k, device):
        from ultralytics import YOLO
        self.yolo = {v: YOLO(str(IOP_DIR / "runs_sat" / f"{v}_fold{k}" / "weights" / "best.pt")) for v in ("upper", "lower")}
        self.model = None


class ArchCtx:
    """Proposed detector / jaw / crops / ordered decoder with the arch-context numbering model
    (iop/train_iop_archctx.py, variant archctx; chosen on validation 2026-11-28). Same outputs as Proposed."""
    names = ("", "_hung", "_raw")
    variant = "archctx"

    def __init__(self, k, device):
        import torch
        from ultralytics import YOLO
        import train_iop_archctx as AC
        self.torch, self.device, self.AC = torch, device, AC
        self.seg = YOLO(str(IOP_DIR / "runs_yolo_seg" / f"fold{k}" / "weights" / "best.pt"))
        self.model = AC.ArchModel(context=self.variant == "archctx").to(device)
        self.model.load_state_dict(torch.load(IOP_DIR / "model_kfold" / self.variant / f"fold{k}" / "best.pth", map_location=device))
        self.model.eval()

    def detect(self, img):
        from PIL import Image
        from e2e_proposed_iop import crops_and_meta
        from e2e_common import cap_detections
        r = self.seg.predict(img, imgsz=640, device=0, verbose=False, retina_masks=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        polys = [p.astype(np.float32) for p in r.masks.xy] if r.masks is not None else []
        cents = [p.mean(0) if len(p) else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for p, b in zip(polys, boxes)]
        jaw = classify([c[0] for c in cents], [c[1] for c in cents]) if cents else None
        if len(boxes) == 0 or jaw is None:
            return None
        keep = cap_detections(r.boxes.conf.cpu().numpy())  # > 16 detections -> 16 most confident
        boxes, polys = boxes[keep], [polys[i] for i in keep]
        x, m = crops_and_meta(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])), polys, boxes, jaw)
        return boxes, jaw, x, m

    def number(self, model, x, m, jaw):
        """arch-level model -> softmax probabilities (n, 16)."""
        torch = self.torch
        mm = torch.cat([m, torch.from_numpy(self.AC.rel_features(m.numpy()))], 1)
        with torch.no_grad():
            out = model(x[None].to(self.device), mm[None].to(self.device), torch.ones(1, len(x), dtype=torch.bool, device=self.device))
        return torch.softmax(out, -1)[0].cpu().numpy()

    @staticmethod
    def records(P, m, jaw, boxes, fdis, gt_boxes):
        from evaluate_iop_kfold import hungarian, decode
        from decoder_variants_iop import ordered
        return [record(fdis, gt_boxes, boxes, [decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
                for cls in (ordered(P, m.numpy(), jaw), hungarian(P), P.argmax(1))]

    def __call__(self, img, fdis, gt_boxes, view=None):
        d = self.detect(img)
        if d is None:
            rec = record(fdis, gt_boxes, [], [], [], None)
            return [rec] * len(self.names)
        boxes, jaw, x, m = d
        return self.records(self.number(self.model, x, m, jaw), m, jaw, boxes, fdis, gt_boxes)


class ProposedAndArchCtx(ArchCtx):
    """AIHub only: one YOLO-seg pass feeds both numbering models (saves a full detector pass over the
    71,520 arches). Writes aihub_proposed[_hung|_raw] and aihub_archctx[_hung|_raw]; a name starting with
    '@' is saved under its own name instead of {tag}_{pipeline}{suffix}."""
    names = ("@proposed", "@proposed_hung", "@proposed_raw", "@archctx", "@archctx_hung", "@archctx_raw")

    def __init__(self, k, device):
        super().__init__(k, device)
        from train_iop_kfold import build
        self.per_tooth = build("proposed").to(device)
        self.per_tooth.load_state_dict(self.torch.load(IOP_DIR / "model_kfold" / "proposed" / f"fold{k}" / "best.pth", map_location=device))
        self.per_tooth.eval()

    def __call__(self, img, fdis, gt_boxes, view=None):
        d = self.detect(img)
        if d is None:
            rec = record(fdis, gt_boxes, [], [], [], None)
            return [rec] * len(self.names)
        boxes, jaw, x, m = d
        with self.torch.no_grad():
            P0 = self.per_tooth(x.to(self.device), m.to(self.device)).cpu().numpy()
        return (self.records(P0, m, jaw, boxes, fdis, gt_boxes)
                + self.records(self.number(self.model, x, m, jaw), m, jaw, boxes, fdis, gt_boxes))


PIPES = {"proposed": Proposed, "ghorbani": Ghorbani, "yoon": YoonDet, "sat": SATDet, "sat_iop": SATRetrained,
         "archctx": ArchCtx, "proposed_archctx": ProposedAndArchCtx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=list(PIPES), required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--subset", choices=["all", "test"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_complexity()
    keys = arch_list(args.subset)[: args.limit] if args.limit else arch_list(args.subset)
    tag = "aihub_smoke" if args.limit else ("aihub" if args.subset == "all" else "aihub_test")
    base = f"{tag}_{args.pipeline}"
    print(f"AIHub e2e {args.pipeline}: {len(keys)} arches", flush=True)
    out_name = lambda suffix: f"{tag}_{suffix[1:]}" if suffix.startswith("@") else base + suffix
    for k in args.folds:
        if all((RES / f"e2e_{out_name(sfx)}_fold{k}.json").exists() for sfx in PIPES[args.pipeline].names):
            print(f"[{base} fold{k}] exists - skipped"); continue
        part = RES / f"e2e_{base}_fold{k}.partial.pkl"
        outs = pickle.load(open(part, "rb")) if part.exists() else [dict() for _ in PIPES[args.pipeline].names]
        pipe = PIPES[args.pipeline](k, device)
        todo = [key for key in keys if key not in outs[0]]
        for i, key in enumerate(todo):
            fdis, gt_boxes, path = load_gt(key)
            for o, rec in zip(outs, pipe(cv2.imread(str(path)), fdis, gt_boxes, view=key.split("|")[2])):
                o[key] = rec
            if (i + 1) % CKPT_EVERY == 0:
                pickle.dump(outs, open(part, "wb"))
                print(f"[{base} fold{k}] {len(outs[0])}/{len(keys)}", flush=True)
        for suffix, o in zip(PIPES[args.pipeline].names, outs):
            save(out_name(suffix), k, o)
        part.unlink(missing_ok=True)
        print(f"[{base} fold{k}] done, {len(outs[0])} arches", flush=True)


if __name__ == "__main__":
    main()
