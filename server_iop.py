"""
Web tool for the IOP-Compass MAIN model (2026-12-02). Sibling of server.py (the AIHub-era tool, left unchanged).

The whole pipeline runs here with the paper's own code, so the tool shows exactly what the paper evaluates:
  detector   iop/runs_yolo_seg/fold{k} YOLOv8n-seg (old detector, decision A-1), imgsz 640, conf 0.25 (default)
  jaw        parabola fit on the mask centroids (evaluate_iop_jaw_parabola.classify), a > 0 -> upper
  numbering  relpos (iop/model_kfold/relpos/fold{k}): ResNet18 crop + MLP on 4 box coords + 6 arch-relative features
  decoding   argmax / Hungarian / anatomically ordered / ordered + pair-gap term (w = 0.5, pair model fit on the
             fold's training patients) - iop/e2e_main_relpos_iop.py
  input      "det": live detections (end-to-end, as Table I);  "gt": ground-truth crops and jaw (as the ablation)
Fold: "auto" uses the fold in which the patient is a TEST patient (no leakage); unknown images use fold 0.
Comparison models (fold k, IOP-Compass retrained): Ghorbani (YOLOv8n + YOLOv8n-cls + per-half resolution), Yoon
(Cascade R-CNN, needs mmdet + CUDA).

Images: open iop/det_data/images/*.png (named Patient_<id>_<jaw>.png) to get ground truth and the auto fold.
Usage:  .venv/Scripts/python.exe server_iop.py            (CPU by default; GPU: set CHAI_IOP_DEVICE=cuda)
        then open http://localhost:5001
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request
from PIL import Image

ROOT = Path(__file__).resolve().parent
IOP = ROOT / "iop"
sys.path.insert(0, str(IOP))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as AC  # noqa: E402  (NOT train_iop_archgap: that import patches AC)
import e2e_aihub_iop as A  # noqa: E402
from e2e_common import DET, cap_detections, match, ghorbani_resolve, ghorbani_infer_jaw, FDI_TO_IDX  # noqa: E402
from e2e_proposed_iop import crops_and_meta  # noqa: E402
from evaluate_iop_kfold import hungarian, decode  # noqa: E402
from evaluate_iop_jaw_parabola import classify  # noqa: E402
from decoder_variants_iop import ordered  # noqa: E402
from gap_decoder_iop import train_gap_model, pair_features, gap_ordered, sort_arch  # noqa: E402

W_MAIN = 0.5
DEVICE = torch.device("cuda" if os.environ.get("CHAI_IOP_DEVICE") == "cuda" and torch.cuda.is_available() else "cpu")
YOLO_DEV = 0 if DEVICE.type == "cuda" else "cpu"

app = Flask(__name__, static_folder=str(ROOT / "web_iop"), static_url_path="")


@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/")
def index():
    return app.send_static_file("index.html")


# ---------------- data ----------------
GT = json.loads((DET / "gt_index.json").read_text(encoding="utf-8"))
ROWS = T.load_rows()
with open(IOP / "csv" / "features_iop.csv", encoding="utf-8") as f:
    FOLD_OF = {r["patient_id"]: int(r["fold"]) for r in csv.DictReader(f)}


def parse_name(name):
    """Patient_193_lower.png (iop/det_data/images) or the original IOP-Compass IOP_Lower_193.png"""
    stem = Path(name or "").stem
    m = re.match(r"(Patient_\d+)_(upper|lower)", stem, re.I)
    if m:
        return m.group(1), m.group(2).lower()
    m = re.match(r"IOP_(Upper|Lower|Down)_(\d+)", stem, re.I)  # original IOP-Compass files: IOP_Upper_n / IOP_Down_n
    if m:
        return f"Patient_{int(m.group(2))}", ("upper" if m.group(1).lower() == "upper" else "lower")
    return None, None


# AIHub (external test set): image_name -> "split|image|jaw" key of e2e_aihub_iop; labels are read on demand,
# one JSON per opened image (A.load_gt). AIHub labels teeth 1-6 only.
_AIHUB = {}
with open(A.CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        _AIHUB.setdefault(r["image_name"], f"{r['orig_split']}|{r['image_name']}|{r['jaw']}")


def aihub_gt(name):
    key = _AIHUB.get(Path(name or "").name)
    if not key:
        return None, None
    fdis, boxes, _ = A.load_gt(key)
    return key.split("|")[2], {"fdis": fdis, "boxes": boxes, "row_ids": None, "source": "aihub", "labeled_digits": 6}


# ---------------- models (lazy, cached per fold) ----------------
_cache = {}


def models(k):
    if k not in _cache:
        from ultralytics import YOLO
        seg = YOLO(str(IOP / "runs_yolo_seg" / f"fold{k}" / "weights" / "best.pt"))
        num = AC.ArchModel(context=False).to(DEVICE)  # relpos: 4 + 6 meta inputs, no Transformer
        num.load_state_dict(torch.load(IOP / "model_kfold" / "relpos" / f"fold{k}" / "best.pth", map_location=DEVICE))
        num.eval()
        tr, _, _ = T.split_fold(ROWS, k)
        gm = train_gap_model(tr)[0]
        _cache[k] = {"seg": seg, "num": num, "gap": gm}
    return _cache[k]


def simplify(poly, n=90):
    poly = np.asarray(poly, float)
    if len(poly) > n:
        poly = poly[np.linspace(0, len(poly) - 1, n).astype(int)]
    return poly.round(1).tolist()


def read_image():
    data = np.frombuffer(request.files["image"].read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resolve_fold(patient, aihub=False):
    f = request.form.get("fold", "auto")
    if f != "auto":
        return int(f), "manual"
    if patient in FOLD_OF:
        return FOLD_OF[patient], "auto (test fold of this patient)"
    if aihub:
        return 0, "AIHub external test (every fold model is valid; fold 0 by default)"
    return 0, "default (unknown image)"


def lookup(name):
    """-> patient, jaw_gt, gt dict or None, fold, fold source"""
    patient, jaw_gt = parse_name(name)
    if patient:
        k, src = resolve_fold(patient)
        return patient, jaw_gt, gt_of(patient, jaw_gt), k, src
    jaw_gt, gt = aihub_gt(name)
    k, src = resolve_fold(None, aihub=gt is not None)
    return None, jaw_gt, gt, k, src


def gt_of(patient, jaw):
    g = GT.get(f"{patient}|{jaw}")
    if not g:
        return None
    fdis = [int(x) for x in g["boxes"]]
    return {"fdis": fdis, "boxes": [g["boxes"][str(x)] for x in fdis], "row_ids": [g["row_ids"][str(x)] for x in fdis],
            "source": "iop", "labeled_digits": 8}


def missing_1to6(fdis):
    fd = set(fdis)
    return sorted(q * 10 + d for q in {f // 10 for f in fd} for d in range(1, 9) if q * 10 + d not in fd and d <= 6)


@app.route("/api/main", methods=["POST"])
def api_main():
    try:
        img = read_image()
        patient, jaw_gt, gt, k, fold_src = lookup(request.form.get("image_name"))
        mode = request.form.get("input", "det")
        M = models(k)
        H, W = img.shape[:2]
        dets = []
        if mode == "gt":
            if gt is None or gt.get("source") != "iop":
                return jsonify({"success": False, "error": "GT-crop input needs an IOP-Compass image (Patient_<id>_<jaw>.png or IOP_Upper/Down_<id>.png)"})
            rs = [ROWS[r] for r in gt["row_ids"]]
            boxes = np.array(gt["boxes"], float)
            polys = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in boxes]
            cents = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
            jaw = jaw_gt
            m = torch.tensor([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rs], dtype=torch.float32)
            x = torch.stack([T.eval_tf(Image.open(T.CROP_DIR / r["crop"]).convert("RGB")) for r in rs])
            keep_idx = list(range(len(boxes)))
            dets = [{"box": [round(v, 1) for v in b.tolist()], "poly": p, "conf": 1.0, "kept": True} for b, p in zip(boxes, polys)]
        else:
            r = M["seg"].predict(img, imgsz=640, device=YOLO_DEV, verbose=False, retina_masks=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            conf = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            polys = [p.astype(np.float32) for p in r.masks.xy] if r.masks is not None else []
            cents = [p.mean(0) if len(p) else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for p, b in zip(polys, boxes)]
            jaw = classify([c[0] for c in cents], [c[1] for c in cents]) if cents else None
            keep_idx = cap_detections(conf).tolist() if len(conf) else []
            dets = [{"box": [round(float(v), 1) for v in b], "poly": simplify(p), "conf": round(float(c), 3), "kept": i in keep_idx}
                    for i, (b, p, c) in enumerate(zip(boxes, polys, conf))]
            if len(boxes) == 0 or jaw is None:
                return jsonify({"success": True, "fold": k, "fold_source": fold_src, "jaw": jaw, "jaw_gt": jaw_gt,
                                "detections": dets, "teeth": [], "note": "fewer than three detections: no numbers"})
            boxes, polys = boxes[keep_idx], [polys[i] for i in keep_idx]
            x, m = crops_and_meta(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])), polys, boxes, jaw)
        cx = np.array([c[0] for c in cents], float); cy = np.array([c[1] for c in cents], float)
        para = np.polyfit(cx, cy, 2).tolist() if len(cx) >= 3 else None
        coords = m.numpy()
        meta = torch.cat([m, torch.from_numpy(AC.rel_features(coords))], 1)
        with torch.no_grad():
            P = F.softmax(M["num"](x[None].to(DEVICE), meta[None].to(DEVICE),
                                   torch.ones(1, len(x), dtype=torch.bool, device=DEVICE)), -1)[0].cpu().numpy()
        c4 = coords[:, :4].astype(float)
        order, _, _, _ = sort_arch(c4)
        if len(c4) >= 2:
            _, Fp = pair_features(c4, jaw)
            Q = np.clip(M["gap"].predict_proba(Fp), 1e-6, 1)
            cls_gap = gap_ordered(P, c4, jaw, np.log(Q), W_MAIN)
        else:
            Q = np.zeros((0, 3)); cls_gap = P.argmax(1)
        dec = {"raw": P.argmax(1), "hung": hungarian(P), "ordered": ordered(P, coords, jaw), "gap": cls_gap}
        fdi_dec = {n: [decode(jaw, int(c)) for c in v] for n, v in dec.items()}
        labels = [decode(jaw, c) for c in range(16)]
        # ground truth per numbered tooth
        tooth_gt = [None] * len(boxes)
        if gt is not None and jaw_gt is not None:
            mt = match([list(b) for b in boxes], gt["boxes"])
            for g_i, d_i in mt.items():
                tooth_gt[d_i] = gt["fdis"][g_i]
        teeth = []
        for i in range(len(boxes)):
            top = np.argsort(-P[i])[:3]
            b = boxes[i]
            pad = 10
            teeth.append({"box": [round(float(v), 1) for v in b],
                          "crop_box": [max(0, float(np.min(np.asarray(polys[i])[:, 0])) - pad), max(0, float(np.min(np.asarray(polys[i])[:, 1])) - pad),
                                       min(W, float(np.max(np.asarray(polys[i])[:, 0])) + pad), min(H, float(np.max(np.asarray(polys[i])[:, 1])) + pad)],
                          "centroid": [round(float(cents[keep_idx[i]][0]), 1), round(float(cents[keep_idx[i]][1]), 1)],
                          "meta": [round(float(v), 4) for v in meta[i].tolist()],
                          "top3": [[labels[int(c)], round(float(P[i, c]), 4)] for c in top],
                          "probs": {str(labels[c]): round(float(P[i, c]), 4) for c in range(16)},
                          "pred": {n: int(v[i]) for n, v in fdi_dec.items()},
                          "gt": tooth_gt[i]})
        pairs = [{"a": int(order[j]), "b": int(order[j + 1]), "probs": [round(float(v), 4) for v in Q[j]], "g": int(Q[j].argmax())}
                 for j in range(len(order) - 1)]
        summary = None
        if gt is not None:
            mt = match([list(b) for b in boxes], gt["boxes"])
            summary = {}
            for n, v in fdi_dec.items():
                pred = [int(v[mt[g]]) if g in mt else 0 for g in range(len(gt["fdis"]))]
                ok = sum(p == t for p, t in zip(pred, gt["fdis"]))
                summary[n] = {"correct": ok, "n_gt": len(gt["fdis"]), "exact": ok == len(gt["fdis"])}
            summary["n_fp"] = int(len(boxes) - len(mt))
        return jsonify({"success": True, "fold": k, "fold_source": fold_src, "input": mode, "image_size": [W, H],
                        "patient": patient, "jaw": jaw, "jaw_gt": jaw_gt, "parabola": para, "w": W_MAIN,
                        "detections": dets, "teeth": teeth, "order": [int(i) for i in order], "pairs": pairs,
                        "summary": summary, "gt": ({"fdis": gt["fdis"], "boxes": gt["boxes"], "missing_1to6": missing_1to6(gt["fdis"]), "source": gt["source"], "labeled_digits": gt["labeled_digits"]}
                                                   if gt else None)})
    except Exception as e:  # report to the page instead of a bare 500
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"{type(e).__name__}: {e}"})


_cmp = {}


def load_yoon(k):
    """Yoon's fold-k Cascade R-CNN like e2e_aihub_iop.YoonDet, but on this server's device (CPU works with mmdet,
    only slower) instead of the hard-coded cuda:0."""
    import copy
    import glob
    from mmdet.apis import init_detector, inference_detector
    from mmengine.config import Config
    wd = IOP / "runs_yoon" / f"fold{k}"
    best = sorted(glob.glob(str(wd / "best_*.pth")))[-1]
    cfg_p = str(wd / "config.py") if (wd / "config.py").exists() else sorted(glob.glob(str(wd / "*" / "vis_data" / "config.py")))[-1]
    cfg = Config.fromfile(cfg_p)
    if cfg.get("test_dataloader") is None:  # same fix as e2e_aihub_iop.YoonDet
        cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
        cfg.test_dataloader.dataset.pipeline = [t for t in cfg.test_dataloader.dataset.pipeline if t["type"] != "LoadAnnotations"]
    p = A.YoonDet.__new__(A.YoonDet)
    p.infer = inference_detector
    p.model = init_detector(cfg, best, device="cuda:0" if DEVICE.type == "cuda" else "cpu")
    return p


@app.route("/api/compare", methods=["POST"])
def api_compare():
    try:
        img = read_image()
        patient, jaw_gt, gt, k, fold_src = lookup(request.form.get("image_name"))
        name = request.form.get("model", "ghorbani")
        if name == "ghorbani":
            if ("ghorbani", k) not in _cmp:
                _cmp[("ghorbani", k)] = A.Ghorbani.__new__(A.Ghorbani)
                p = _cmp[("ghorbani", k)]
                import ghorbani_iop_kfold as G
                from ultralytics import YOLO
                p.G, p.device = G, DEVICE
                p.det = YOLO(str(G.RUNS / f"det_fold{k}" / "weights" / "best.pt"))
                p.cls = G.build_cls(DEVICE)
                p.cls.load_state_dict(torch.load(G.MODELS / f"fold{k}" / "classify_best.pth", map_location=DEVICE)); p.cls.eval()
            p = _cmp[("ghorbani", k)]; G = p.G
            r = p.det.predict(img, conf=G.CONF_THRESHOLD, verbose=False, device=YOLO_DEV)[0]
            boxes = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
            if not boxes:
                final, conf, jaw = [], [], None
            else:
                probs = np.asarray(G.crop_and_classify(img, boxes, p.cls, DEVICE, G.eval_tf))
                jaw = classify([(b[0] + b[2]) / 2 for b in boxes], [(b[1] + b[3]) / 2 for b in boxes]) or ghorbani_infer_jaw(probs)
                final = [int(f) for f in ghorbani_resolve(boxes, probs, jaw)]
                conf = [float(probs[i, FDI_TO_IDX[int(f)]]) for i, f in enumerate(final)]
        elif name == "yoon":
            if ("yoon", k) not in _cmp:
                _cmp[("yoon", k)] = load_yoon(k)
            p = _cmp[("yoon", k)]
            res = p.infer(p.model, img).pred_instances
            keep = (res.scores >= 0.25).cpu().numpy()
            boxes = res.bboxes.cpu().numpy()[keep]; labels = res.labels.cpu().numpy()[keep]
            conf = res.scores.cpu().numpy()[keep]
            if len(boxes):  # class-agnostic NMS, as the paper evaluates Yoon (iop/yoon_nms_iop.py)
                from yoon_nms_iop import class_agnostic_nms
                kk = class_agnostic_nms(boxes, conf)
                boxes, labels, conf = boxes[kk], labels[kk], conf[kk]
            boxes, conf = boxes.tolist(), conf.tolist()
            final = [int(A.FDI32[int(c)]) for c in labels]
            jaw = ("upper" if sum(f // 10 in (1, 2) for f in final) >= len(final) / 2 else "lower") if final else None
        elif name == "nguyen":
            # SegmentAnyTooth numbering stage RE-TRAINED per fold on IOP-Compass (iop/sat_train_iop_kfold.py, queue Q8);
            # the published weights are not in this repository (license form), so nothing else is offered
            view = jaw_gt or request.form.get("view")
            wts = {v: IOP / "runs_sat" / f"{v}_fold{k}" / "weights" / "best.pt" for v in ("upper", "lower")}
            if view not in wts:
                return jsonify({"success": False, "error": "SegmentAnyTooth needs the view (jaw): open an image named Patient_<id>_<jaw>.png"})
            if not wts[view].exists():
                return jsonify({"success": False, "error": f"Re-trained SegmentAnyTooth for fold {k} not available yet (queue step Q8): {wts[view]}"})
            if ("nguyen", k, view) not in _cmp:
                from ultralytics import YOLO
                _cmp[("nguyen", k, view)] = YOLO(str(wts[view]))
            r = _cmp[("nguyen", k, view)].predict(img, verbose=False, device=YOLO_DEV)[0]
            if r.boxes is None or len(r.boxes) == 0:
                boxes, final, conf = [], [], []
            else:
                boxes = r.boxes.xyxy.cpu().numpy().tolist()
                final = [int(r.names[int(c)][-2:]) for c in r.boxes.cls.cpu().numpy()]
                conf = r.boxes.conf.cpu().numpy().tolist()
            jaw = view
        else:
            return jsonify({"success": False, "error": f"unknown model {name}"})
        gt_of_det = [None] * len(boxes); summary = None
        if gt is not None:
            mt = match(boxes, gt["boxes"])
            for g_i, d_i in mt.items():
                gt_of_det[d_i] = gt["fdis"][g_i]
            pred = [int(final[mt[g]]) if g in mt else 0 for g in range(len(gt["fdis"]))]
            ok = sum(a == b for a, b in zip(pred, gt["fdis"]))
            summary = {"correct": ok, "n_gt": len(gt["fdis"]), "exact": ok == len(gt["fdis"]), "n_fp": int(len(boxes) - len(mt)),
                       "duplicated": sorted({f for f in final if final.count(f) > 1})}
        return jsonify({"success": True, "model": name, "fold": k, "fold_source": fold_src, "jaw": jaw, "jaw_gt": jaw_gt,
                        "detections": [{"box": [round(float(v), 1) for v in b], "fdi": f, "conf": round(float(c), 3), "gt": g}
                                       for b, f, c, g in zip(boxes, final, conf, gt_of_det)],
                        "summary": summary, "gt": ({"fdis": gt["fdis"], "boxes": gt["boxes"], "source": gt["source"], "labeled_digits": gt["labeled_digits"]} if gt else None)})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"{type(e).__name__}: {e}"})


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "device": str(DEVICE), "w": W_MAIN, "folds_loaded": sorted(_cache)})


if __name__ == "__main__":
    print(f"IOP main-model tool on {DEVICE} -> http://localhost:5001")
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=False)
