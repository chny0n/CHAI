"""
Hard showcase cases (2026-12-02, user request): IOP-Compass arches that the proposed main pipeline numbers
COMPLETELY correctly end to end while the comparison models fail. Main pipeline = web tool /api/main
(server_iop.py, old YOLOv8n-seg -> parabola jaw -> relpos -> ordered + gap term, w = 0.5), each patient in its
TEST fold, on CPU. Comparison models = their existing end-to-end records (results/e2e_{ghorbani,yoon}_fold{k}.json,
the files behind Table I); SegmentAnyTooth is added automatically when results/e2e_sat_iop_fold{k}.json exists.

Hardness score (higher = harder, printed with its parts): missing teeth among 1-6, asymmetric missing pattern,
and how badly the comparison models fail (wrong teeth, duplicated numbers, false positives), summed over them.
Output: printed top list + C:/Users/chnyon/Desktop/figures_iop/hard_cases_iop.json (outside the public repo).
Usage: .venv/Scripts/python.exe figures/find_hard_cases_iop.py [--top 25]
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

RES = ROOT / "iop" / "results"
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def missing_pattern(fdis):
    fd = set(fdis); miss = {}
    for q in {f // 10 for f in fd}:
        miss[q] = {d for d in range(1, 7) if q * 10 + d not in fd}
    qs = sorted(miss)
    asym = len(qs) == 2 and miss[qs[0]] != miss[qs[1]]
    return sorted(q * 10 + d for q in qs for d in miss[q]), asym


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    others = {}
    for name in ("ghorbani", "yoon", "sat_iop"):
        recs = {}
        for k in range(5):
            p = RES / f"e2e_{name}_fold{k}.json"
            if p.exists():
                recs.update(json.loads(p.read_text()))
        if recs:
            others[name] = recs
    print("comparison records:", {n: len(r) for n, r in others.items()}, flush=True)
    client = S.app.test_client()
    keys = sorted(S.GT, key=lambda k: S.FOLD_OF.get(k.split("|")[0], 9))
    cases, t0, n_ok = [], time.time(), 0
    for n, key in enumerate(keys):
        patient, jaw = key.split("|")
        if patient not in S.FOLD_OF:
            continue
        f = S.DET / S.GT[key]["file"]
        d = client.post("/api/main", data={"image": (io.BytesIO(f.read_bytes()), f.name), "image_name": f.name,
                                           "fold": "auto", "input": "det"}, content_type="multipart/form-data").get_json()
        if n % 200 == 0:
            print(f"  {n}/{len(keys)}  {time.time() - t0:.0f}s", flush=True)
        if not d.get("success") or not d.get("summary") or not d["summary"]["gap"]["exact"] or d["summary"]["n_fp"]:
            continue
        n_ok += 1
        fail = {}
        for name, recs in others.items():
            r = recs.get(key)
            if r is None or r["gt"] == r["pred"]:
                continue
            wrong = sum(g != p for g, p in zip(r["gt"], r["pred"]))
            dup = len(r["final_all"]) - len(set(r["final_all"]))
            fail[name] = {"wrong": wrong, "of": len(r["gt"]), "dup": dup, "fp": r["n_fp"]}
        if len(fail) < len(others):  # every comparison model must fail
            continue
        miss, asym = missing_pattern(S.GT[key] and [int(x) for x in S.GT[key]["boxes"]])
        score = 3 * len(miss) + 3 * asym + sum(v["wrong"] + v["dup"] + 0.5 * v["fp"] for v in fail.values())
        cases.append({"key": key, "fold": d["fold"], "teeth": len(d["teeth"]), "missing_1to6": miss, "asymmetric": asym,
                      "proposed": f"{d['summary']['gap']['correct']}/{d['summary']['gap']['n_gt']}",
                      "proposed_w0_exact": d["summary"]["ordered"]["exact"], "others": fail, "score": round(score, 1)})
    cases.sort(key=lambda c: -c["score"])
    OUT.mkdir(exist_ok=True)
    (OUT / "hard_cases_iop.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
    print(f"\nproposed fully correct (no FP): {n_ok} arches; all comparison models fail on {len(cases)} of them "
          f"({time.time() - t0:.0f}s)")
    for c in cases[:a.top]:
        oth = " | ".join(f"{k} {v['wrong']}/{v['of']} wrong, dup {v['dup']}, fp {v['fp']}" for k, v in c["others"].items())
        print(f"  {c['score']:5.1f}  {c['key']:20s} fold {c['fold']} | missing {c['missing_1to6']}{' asym' if c['asymmetric'] else ''} "
              f"| gap needed {not c['proposed_w0_exact']} | {oth}")


if __name__ == "__main__":
    main()
