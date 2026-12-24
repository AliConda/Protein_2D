"""check_records.py - recompute the paper's headline numbers from the recorded logs.

Needs no GPU, no benchmark download and no TensorFlow. It reads records/ and the frozen split,
recomputes each reported mean and standard deviation, and exits non-zero if any of them differs
from the published value. It scores nothing and writes nothing.

    python code/check_records.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_paths import RECORDS, REPO

FROZEN = REPO / "experiment2_grouped_split" / "frozen"
SEEDS = (1, 2, 3, 4, 5)
CONFIG = "group_amp_micro8_lr0.0001_seed{}"
failed = 0


def report(what, got, expected, digits=4):
    global failed
    ok = round(got, digits) == round(expected, digits)
    failed += not ok
    print(f"  [{'ok' if ok else 'DIFFERS'}] {what}: {got:.{digits}f} (paper {expected:.{digits}f})")


def check(what, ok):
    global failed
    failed += not ok
    print(f"  [{'ok' if ok else 'FAILED'}] {what}")


def best_validation(run):
    return pd.Series([pd.read_csv(RECORDS / f"{run}_{CONFIG.format(s)}" / "training_log.csv")
                      .valid_fmax.max() for s in SEEDS])


def main():
    print("Experiment 1, benchmark split")
    # The paper's 0.3358 is the mean of the five values after rounding each to four decimals, as
    # collect_seeds.py does. Unrounded, the same five values average 0.3357.
    v = best_validation("cc_nov3d_run1")
    print(f"       unrounded mean {v.mean():.6f}")
    v = v.round(4)
    report("validation Fmax, mean", v.mean(), 0.3358)
    report("validation Fmax, sd", v.std(ddof=1), 0.0058)
    t = pd.read_csv(RECORDS / "cc_test_final" / "per_seed_fmax.csv").fmax
    s = json.loads((RECORDS / "cc_test_final" / "summary.json").read_text())
    report("test Fmax, mean", t.mean(), 0.2785)
    report("test Fmax, sd", t.std(ddof=1), 0.0184)
    report("test frequency baseline", s["frequency_fmax"], 0.3177)

    print("Experiment 2, grouped split")
    v = best_validation("exp2_cc_designG")
    report("validation Fmax, mean", v.mean(), 0.2799)
    report("validation Fmax, sd", v.std(ddof=1), 0.0046)
    t = []
    for seed in SEEDS:
        d = pd.read_csv(RECORDS / f"exp2_cc_designG_{CONFIG.format(seed)}" / "test_fmax.csv")
        t.append(float(d.loc[d["set"] == "test_full", "fmax"].iloc[0]))
    t = pd.Series(t)
    report("test Fmax, mean", t.mean(), 0.2950)
    report("test Fmax, sd", t.std(ddof=1), 0.0028)

    print("Configurations")
    for run in ("cc_nov3d_run1", "exp2_cc_designG"):
        c = [json.loads((RECORDS / f"{run}_{CONFIG.format(s)}" / "settings.json").read_text())
             for s in SEEDS]
        differ = sorted(k for k in c[0] if len({str(x.get(k)) for x in c}) > 1)
        check(f"{run}: the five runs differ only in the seed", differ == ["seed"])

    print("Frozen split")
    for line in (FROZEN / "SHA256SUMS.txt").read_text().splitlines():
        want, name = line.split()
        check(f"{name} matches its recorded SHA-256",
              hashlib.sha256((FROZEN / name).read_bytes()).hexdigest() == want)
    m = pd.read_csv(FROZEN / "split_designG.csv")
    n = m.split.value_counts()
    check("11,225 / 2,402 / 2,386 chains",
          (n["train"], n["valid"], n["test"]) == (11225, 2402, 2386) and m.chain.is_unique)
    check("no sequence family crosses a split",
          bool((m.groupby("family_id").split.nunique() == 1).all()))

    print("\nall recorded numbers agree with the paper" if not failed else f"\n{failed} DIFFER")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
