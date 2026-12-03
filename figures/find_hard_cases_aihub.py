"""
Hard showcase cases on AIHub (external test, 2026-12-02, user request), fold-0 models (the web tool's AIHub
default). Ghorbani: its end-to-end record results/e2e_aihub_ghorbani_fold0.json (queue Q1). Proposed and
Yoon + NMS: run through the web tool's endpoints (server_iop.py) on CPU, so the numbers match what the tool shows.

1. candidates = AIHub arches Ghorbani gets wrong, ranked by missing teeth among 1-6 (AIHub labels only 1-6),
   asymmetric pattern, Ghorbani's wrong teeth; the top --n go to the proposed pipeline
2. keep arches the proposed pipeline numbers fully correctly on the labelled teeth
3. the top --yoon of them go to Yoon + NMS; keep those Yoon also gets wrong
Output: printed list + C:/Users/chnyon/Desktop/figures_iop/hard_cases_aihub.json (outside the public repo).
Usage: .venv/Scripts/python.exe figures/find_hard_cases_aihub.py [--n 600] [--yoon 40]
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "iop"))
import server_iop as S  # noqa: E402

OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def pattern(fdis):
    fd = set(fdis); miss = {q: {d for d in range(1, 7) if q * 10 + d not in fd} for q in {f // 10 for f in fd}}
    qs = sorted(miss)
    return sorted(q * 10 + d for q in qs for d in miss[q]), len(qs) == 2 and miss[qs[0]] != miss[qs[1]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600); ap.add_argument("--yoon", type=int, default=40)
    a = ap.parse_args()
    gh = json.loads((ROOT / "iop" / "results" / "e2e_aihub_ghorbani_fold0.json").read_text())
    cands = []
    for key, r in gh.items():
        if r["gt"] == r["pred"]:
            continue
        miss, asym = pattern(r["gt"])
        if not miss:
            continue
        wrong = sum(g != p for g, p in zip(r["gt"], r["pred"]))
        cands.append((len(miss) + 2 * asym + wrong, key, miss, asym, wrong, len(r["gt"])))
    cands.sort(reverse=True)
    print(f"Ghorbani wrong on {sum(r['gt'] != r['pred'] for r in gh.values())} / {len(gh)} AIHub arches; "
          f"{len(cands)} of them with missing teeth; running the proposed pipeline on the top {a.n}", flush=True)
    client = S.app.test_client(); t0 = time.time(); ok = []

    def post(url, key, **extra):
        _, _, path = S.A.load_gt(key); name = key.split("|")[1]
        return client.post(url, data={"image": (io.BytesIO(Path(path).read_bytes()), name), "image_name": name, "fold": "0", **extra},
                           content_type="multipart/form-data").get_json()

    for n, (sc, key, miss, asym, wrong, nt) in enumerate(cands[:a.n]):
        d = post("/api/main", key, input="det")
        if n % 100 == 0:
            print(f"  proposed {n}/{a.n} {time.time() - t0:.0f}s", flush=True)
        if d.get("success") and d.get("summary") and d["summary"]["gap"]["exact"]:
            ok.append({"key": key, "image": key.split("|")[1], "jaw": key.split("|")[2], "missing_1to6": miss, "asymmetric": asym,
                       "teeth_labeled": nt, "ghorbani_wrong": wrong, "proposed_fp_incl_unlabeled_7_8": d["summary"]["n_fp"]})
    print(f"proposed fully correct on {len(ok)} of them; Yoon + NMS on the top {a.yoon}", flush=True)
    out = []
    for c in ok[:a.yoon]:
        d = post("/api/compare", c["key"], model="yoon")
        if not d.get("success"):
            continue
        s = d["summary"]
        if s["exact"]:
            continue
        c["yoon_nms"] = {"correct": s["correct"], "of": s["n_gt"], "dup": s["duplicated"],
                         "wrong": [(x["gt"], x["fdi"]) for x in d["detections"] if x["gt"] is not None and x["fdi"] != x["gt"]]}
        out.append(c)
    OUT.mkdir(exist_ok=True)
    (OUT / "hard_cases_aihub.json").write_text(json.dumps({"proposed_ok": ok, "all_fail": out}, indent=1), encoding="utf-8")
    print(f"\n{len(out)} AIHub arches: proposed correct, Ghorbani and Yoon + NMS wrong ({time.time() - t0:.0f}s)")
    for c in out[:20]:
        print(f"  {c['image']:18s} {c['jaw']:5s} | missing {c['missing_1to6']}{' asym' if c['asymmetric'] else ''} | "
              f"Ghorbani {c['ghorbani_wrong']} wrong | Yoon+NMS {c['yoon_nms']['correct']}/{c['yoon_nms']['of']} dup {c['yoon_nms']['dup']}")


if __name__ == "__main__":
    main()
