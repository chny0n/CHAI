"""
End-to-end candidates for the gap-term figure (2026-12-02, user request: Fig. 3 example from the END-TO-END
pipeline, not from ground-truth crops). Runs the web tool's /api/main (server_iop.py, i.e. the paper's main
pipeline: old YOLOv8n-seg -> parabola jaw -> relpos -> ordered + gap term, w = 0.5) through Flask's test client on
every IOP-Compass arch with a missing tooth among 1-6, each in the fold where its patient is a TEST patient.

Keeps arches where, end to end,
  - the ordered assignment WITHOUT the gap term is wrong and WITH it every ground-truth tooth is correct,
  - no false positive and no missed tooth (so the panels show only real teeth),
  - every real gap between matched consecutive teeth is predicted with the right size by the pair model.
Ranks by: argmax has a duplicate (panel a), number of teeth fixed by the gap term, fewer missing teeth.
CPU by default (the GPU is busy with the queue). Output: printed table + C:/Users/chnyon/Desktop/figures_iop/
gap_e2e_candidates.json (outside the public repo).
Usage: .venv/Scripts/python.exe figures/find_gap_example_e2e_iop.py
"""
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "iop"))
import server_iop as S  # noqa: E402
from decoder_variants_iop import SLOT_ORDER  # noqa: E402
from evaluate_iop_kfold import decode  # noqa: E402

OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def main():
    client = S.app.test_client()
    keys = [k for k, g in S.GT.items()
            if S.missing_1to6([int(x) for x in g["boxes"]]) and k.split("|")[0] in S.FOLD_OF]
    keys.sort(key=lambda k: S.FOLD_OF[k.split("|")[0]])  # one fold at a time -> models loaded once per fold
    print(f"{len(keys)} arches with a missing tooth among 1-6", flush=True)
    cands, t0 = [], time.time()
    for n, key in enumerate(keys):
        patient, jaw = key.split("|")
        f = S.DET / S.GT[key]["file"]
        d = client.post("/api/main", data={"image": (io.BytesIO(f.read_bytes()), f.name), "image_name": f.name,
                                           "fold": "auto", "input": "det"}, content_type="multipart/form-data").get_json()
        if n % 50 == 0:
            print(f"  {n}/{len(keys)}  {time.time() - t0:.0f}s", flush=True)
        if not d.get("success") or not d.get("summary") or d["jaw"] != jaw:
            continue
        s, T = d["summary"], d["teeth"]
        if not s["gap"]["exact"] or s["ordered"]["exact"] or s["n_fp"] or s["gap"]["correct"] != s["gap"]["n_gt"]:
            continue
        slots = SLOT_ORDER[jaw]
        lab = [decode(jaw, c) for c in range(16)]
        ok_gaps, real = True, 0
        for p in d["pairs"]:
            ga, gb = T[p["a"]]["gt"], T[p["b"]]["gt"]
            if ga is None or gb is None:
                ok_gaps = False; break
            tg = min(slots.index(lab.index(gb)) - slots.index(lab.index(ga)) - 1, 2)
            real += tg >= 1
            if tg >= 1 and p["g"] != tg:
                ok_gaps = False; break
        if not ok_gaps or real == 0:
            continue
        raw = [t["pred"]["raw"] for t in T]
        fixed = sum(t["pred"]["ordered"] != t["gt"] for t in T)
        cands.append({"key": key, "fold": d["fold"], "teeth": len(T), "missing": d["gt"]["missing_1to6"],
                      "argmax_dup": len(raw) != len(set(raw)), "fixed_by_gap": fixed,
                      "gap_probs": [[T[p["a"]]["gt"], T[p["b"]]["gt"], p["probs"]] for p in d["pairs"] if p["g"] >= 1]})
    cands.sort(key=lambda c: (not c["argmax_dup"], -c["fixed_by_gap"], len(c["missing"]), -c["teeth"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "gap_e2e_candidates.json").write_text(json.dumps(cands, indent=1), encoding="utf-8")
    print(f"\n{len(cands)} end-to-end candidates ({time.time() - t0:.0f}s)")
    for c in cands[:15]:
        print(f"  {c['key']:22s} fold {c['fold']} | {c['teeth']} teeth | missing {c['missing']} | argmax dup {c['argmax_dup']} | "
              f"fixed by gap {c['fixed_by_gap']} | gaps {c['gap_probs']}")


if __name__ == "__main__":
    main()
