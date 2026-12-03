"""
Failure-case candidates for the paper's failure figure (fig:chai_failure_examples), 2026-12-02: the old figure
showed the pre-pivot AIHub model; this lists IOP-Compass test-fold arches that the MAIN pipeline (mainrp_old =
relpos + ordered assignment + gap term, w = 0.5) gets wrong END TO END, from results/e2e_mainrp_old_fold{k}.json.

Each wrong arch is put in one category (first match):
  missed     a GT tooth with no matched detection (pred 0)
  jaw/side   a matched tooth whose FDI tens digit is wrong
  shift      >= 2 wrong teeth on one side, all off by the same +1 or -1 (chain shift)
  single     exactly one wrong tooth (last digit only)
  other      anything else
Within a category, arches with fewer wrong teeth and fewer false positives come first (clean, readable examples).
Also printed: what the comparison models (ghorbani, yoon_nms) do on the same arch.

Output: printed top list per category + C:/Users/chnyon/Desktop/figures_iop/failure_cases_main.json (outside the
public repo: it names dataset images).
Usage: .venv/Scripts/python.exe figures/find_failure_cases_main_iop.py [--top 8]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "iop" / "results"
OUT = Path(r"C:\Users\chnyon\Desktop\figures_iop")


def load(model):
    out = {}
    for k in range(5):
        p = RES / f"e2e_{model}_fold{k}.json"
        if p.exists():
            out.update({key: dict(r, fold=k) for key, r in json.loads(p.read_text(encoding="utf-8")).items()})
    return out


def missing_digits(gt):
    s = set(gt)
    tens = sorted({f // 10 for f in s})
    return [t * 10 + d for t in tens for d in range(1, 7) if t * 10 + d not in s]


def categorize(r):
    wrong = [(g, p) for g, p in zip(r["gt"], r["pred"]) if g != p]
    if not wrong:
        return None, wrong
    if any(p == 0 for _, p in wrong):
        return "missed", wrong
    if any(p // 10 != g // 10 for g, p in wrong):
        return "jaw/side", wrong
    if len(wrong) == 1:
        return "single", wrong
    sides = {g // 10 for g, _ in wrong}
    deltas = {p - g for g, p in wrong}
    if len(sides) == 1 and len(deltas) == 1 and deltas <= {1, -1}:
        return "shift", wrong
    return "other", wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()
    main_ = load("mainrp_old")
    comp = {m: load(m) for m in ("ghorbani", "yoon_nms")}
    print(f"main records: {len(main_)} arches over folds {sorted({r['fold'] for r in main_.values()})}")
    cats = {}
    for key, r in main_.items():
        c, wrong = categorize(r)
        if c is None:
            continue
        item = {"key": key, "fold": r["fold"], "wrong": wrong, "n_wrong": len(wrong), "n_fp": r["n_fp"],
                "missing_1to6": missing_digits(r["gt"]), "conf": round(r["conf"], 3)}
        for m, d in comp.items():
            if key in d:
                item[m] = sum(g != p for g, p in zip(d[key]["gt"], d[key]["pred"]))
        cats.setdefault(c, []).append(item)
    n_fail = sum(len(v) for v in cats.values())
    print(f"failed arches: {n_fail} / {len(main_)}")
    for c in ("shift", "single", "missed", "jaw/side", "other"):
        lst = sorted(cats.get(c, []), key=lambda x: (x["n_wrong"], x["n_fp"], -len(x["missing_1to6"])))
        cats[c] = lst
        print(f"\n== {c}: {len(lst)} arches ==")
        for x in lst[:args.top]:
            w = ", ".join(f"{g}->{p}" for g, p in x["wrong"])
            print(f"  {x['key']:<22} fold {x['fold']}  wrong [{w}]  fp {x['n_fp']}  missing {x['missing_1to6']}  "
                  f"ghorbani {x.get('ghorbani', '-')}  yoon_nms {x.get('yoon_nms', '-')}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "failure_cases_main.json").write_text(json.dumps(cats, indent=1), encoding="utf-8")
    print(f"\nsaved {OUT / 'failure_cases_main.json'}")


if __name__ == "__main__":
    main()
