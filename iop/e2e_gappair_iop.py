"""
archctx + gap-aware ordered assignment, PAIR TERM ONLY (2026-11-30). The fold-0 study of the four gap terms
(gap_decoder_v2_iop.py, scratch analysis) found that the whole gain comes from the pairwise term
log P(#empty positions between consecutive teeth); the end and interior terms hurt arches with missing teeth,
and the image pair model (gap_image_iop.py) was not better than the geometric one. This script:

  1. per fold, fits the geometric pair model (gap_decoder_v2_iop.fit_models, HistGB on the 20 pair
     features of the TRAINING patients' GT boxes);
  2. chooses the pair weight w in {0, 0.25, 0.5, 1} on the VALIDATION patients (GT crops, fold mean,
     accuracy then EM - same rule as gap_decoder_v2_iop), reports the GT-crop test numbers;
  3. runs the archctx pipeline end to end on the fold-k YOLO-seg detections exactly as
     train_iop_archctx.e2e, but numbers each arch with the gap-aware DP (end / interior weights 0).
     Arches with < 2 or > 16 detections fall back to the plain ordered assignment.

Outputs: iop/results/e2e_archctx_gap_fold{k}.json (same format as e2e_archctx_fold{k}.json),
         iop/results/gappair_selection.json (val / test GT-crop table and the chosen w)
Usage:   .venv/Scripts/python.exe -u iop/e2e_gappair_iop.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IOP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(IOP_DIR))
import train_iop_kfold as T  # noqa: E402
import train_iop_archctx as A  # noqa: E402
import gap_decoder_v2_iop as V  # noqa: E402
from decoder_variants_iop import ordered, SLOT_ORDER  # noqa: E402
from evaluate_iop_kfold import decode as fdi_decode  # noqa: E402
from e2e_common import RES, DET, cap_detections, gt_index, record, save  # noqa: E402

W_GRID = [0, 0.25, 0.5, 1.0]
NAME = "archctx_gap"
ZE, ZI = np.zeros((2, V.G)), np.zeros((1, V.G))


def gap_assign(P, coords, jaw, model, w):
    n = len(P)
    if n < 2 or n > 16 or w == 0:
        return ordered(P, coords, jaw)
    g = V.geometry(coords[:, :4], jaw)
    L = np.log(np.clip(P[g["order"]][:, SLOT_ORDER[jaw]], 1e-8, 1))
    lpp = V.logp(model, V.pair_feats(g))
    slots = V.decode(L, lpp, ZE, ZI, w, 0, 0)
    out = np.zeros(n, int); out[g["order"]] = np.array(SLOT_ORDER[jaw])[slots]
    return out


def select(rows, models):
    from val_compare_archctx_iop import arch_val_probs
    per = {s: {w: [] for w in W_GRID} for s in ("val", "test")}
    for k, mk in models.items():
        Pv, iv = arch_val_probs("archctx", k, rows)
        Pt = np.load(RES / f"probs_archctx_fold{k}.npy"); it = json.loads((RES / f"rows_archctx_fold{k}.json").read_text())
        for s, (P, ids) in (("val", (Pv, iv)), ("test", (Pt, it))):
            arches = V.prepare(P, ids, rows, mk)
            for w in W_GRID:
                per[s][w].append(V.score(arches, w, 0, 0))
    mean = lambda lst: {m: float(np.mean([x[m] for x in lst])) for m in ("acc", "em", "em_missing")}
    summ = {s: {w: mean(per[s][w]) for w in W_GRID} for s in per}
    w = max(W_GRID, key=lambda c: (round(summ["val"][c]["acc"], 6), summ["val"][c]["em"]))
    print(f"{'w':>5s} | val acc  val EM val EMm | test acc test EM test EMm  (GT crops, fold mean)")
    for c in W_GRID:
        v, t = summ["val"][c], summ["test"][c]
        print(f"{c:5.2f} | {v['acc'] * 100:7.2f} {v['em'] * 100:7.2f} {v['em_missing'] * 100:7.2f} | "
              f"{t['acc'] * 100:8.2f} {t['em'] * 100:7.2f} {t['em_missing'] * 100:8.2f}" + ("  <- chosen on val" if c == w else ""), flush=True)
    (RES / "gappair_selection.json").write_text(json.dumps(
        {"summary": {s: {str(c): v for c, v in d.items()} for s, d in summ.items()}, "chosen_w": w,
         "test_per_fold": {str(c): per["test"][c] for c in W_GRID}}, indent=1), encoding="utf-8")
    return w


@torch.no_grad()
def e2e(k, model_gap, w, device):
    from e2e_proposed_iop import crops_and_meta
    pk = RES / f"yolo_seg_preds_fold{k}.pkl"
    with open(pk, "rb") as fh:
        seg = pickle.load(fh)
    model = A.ArchModel(context=True).to(device)
    model.load_state_dict(torch.load(T.MODEL_ROOT / "archctx" / f"fold{k}" / "best.pth", map_location=device)); model.eval()
    gt = gt_index(); recs = {}
    for key, p in seg.items():
        v = gt[key]; fdis = [int(f) for f in v["boxes"]]; gb = [v["boxes"][str(f)] for f in fdis]
        boxes, jaw = np.asarray(p["boxes"]), p["pred_jaw"]
        if len(boxes) == 0 or jaw is None:
            recs[key] = record(fdis, gb, [], [], [], None); continue
        keep = cap_detections(p["conf"])
        boxes, polys = boxes[keep], [p["polys"][i] for i in keep]
        x, m = crops_and_meta(Image.open(DET / v["file"]).convert("RGB"), polys, boxes, jaw)
        coords = m.numpy()
        m = torch.cat([m, torch.from_numpy(A.rel_features(coords))], 1)
        P = F.softmax(model(x[None].to(device), m[None].to(device), torch.ones(1, len(x), dtype=torch.bool, device=device)), -1)[0].cpu().numpy()
        cls = gap_assign(P, coords, jaw, model_gap, w)
        recs[key] = record(fdis, gb, boxes, [fdi_decode(jaw, c) for c in cls], P[np.arange(len(cls)), cls], jaw)
    save(NAME, k, recs)
    print(f"[e2e {NAME} fold{k}] {len(recs)} arches, w={w}", flush=True)


def main():
    rows = T.load_rows()
    models = {}
    for k in range(5):
        tr, _, _ = T.split_fold(rows, k)
        models[k] = V.fit_models(tr)
        print(f"fold {k}: pair model fitted", flush=True)
    w = select(rows, models)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for k in range(5):
        e2e(k, models[k]["pair"], w, device)


if __name__ == "__main__":
    main()
