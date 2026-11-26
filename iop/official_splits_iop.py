"""
!!! NOT VALID FOR THE CURRENT DATA (2026-11-26) !!!
The dataset changelog says v2 (2026-11-19) removed 6 duplicate patients and SHUFFLED AND RENUMBERED the
patients, and v3 (2026-11-20) removed one more (993 patients, ids unchanged from v2). The MICCAI splits
below were defined on the v1 ids, so this reproduction does not identify the same patients in our v3/v4
copy. Do not use it; ask the providers for v3-id splits if the 300-patient comparison is needed.

Reproduces the three fixed IOP-Compass splits of Zelelew et al. (MICCAI 2026 satellite) from their
released code (src/iop_compass/data/splits.py, configs/dataset_final_1000.yaml): the eligible patient ids
(all 1,000, require_exact) are sorted, shuffled once with random.Random(42), and seed index k = 1, 2, 3
takes the k-th block of 300 patients from the END of that order as 200 validation + 100 test patients.
The three test blocks (300 patients) were annotated from blank masks without model proposals.

Assumption: the manifest ids are "patient_1" ... "patient_1000" (the JSON patient_id format); the local
copy lacks patients 295 and 995-1000, which still take part in the shuffle.
Output: iop/csv/official_splits.json  {"test_seed1": [...], ..., "val_seed1": [...], "missing_locally": [...]}
Usage:  .venv/Scripts/python.exe iop/official_splits_iop.py
"""
import json
import random
from pathlib import Path

IOP_DIR = Path(__file__).resolve().parent
LOCAL = IOP_DIR.parent.parent / "dataset" / "IOP_compass"


def main():
    eligible = sorted(f"patient_{i}" for i in range(1, 1001))
    shuffled = list(eligible)
    random.Random(42).shuffle(shuffled)
    have = {p.name.lower() for p in LOCAL.iterdir() if p.is_dir()}
    out = {}
    for k in (1, 2, 3):
        hi = len(shuffled) - (k - 1) * 300
        hold = shuffled[hi - 300:hi]
        out[f"val_seed{k}"] = sorted(hold[:200])
        out[f"test_seed{k}"] = sorted(hold[200:])
    tests = [p for k in (1, 2, 3) for p in out[f"test_seed{k}"]]
    assert len(set(tests)) == 300
    out["missing_locally"] = sorted(p for p in eligible if p not in have)
    for k in (1, 2, 3):
        miss = [p for p in out[f"test_seed{k}"] if p not in have]
        print(f"test seed{k}: 100 patients, {100 - len(miss)} available locally, missing {miss}")
    (IOP_DIR / "csv" / "official_splits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
