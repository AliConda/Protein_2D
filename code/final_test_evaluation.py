"""final_test_evaluation.py - the single, locked evaluation on the held-out test set.

Written BEFORE the test set was read, and dry-run against validation, so that on the day the
only untested thing is which split it loads. It follows
docs/records/experiment1_test_protocol.md and nothing else.

What it does, once:
  1. verifies the SHA-256 of all five frozen checkpoints and stops if any differs
  2. loads the test chains, their labels, and the five checkpoints
  3. scores each checkpoint exactly once
  4. computes the two baselines from TRAINING label frequencies only
  5. writes results/cc_test_final/ and stops

What it cannot do: select, tune, retrain, pick a best seed, or run twice over the same output
folder. There is no branch in this file that does any of those.

  python code/final_test_evaluation.py --dry-validation     # full rehearsal, reads validation
  python code/final_test_evaluation.py --approved "<name>, <date>"
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

REFUSAL = (
    "This reads the held-out test set, once and for all.\n"
    "Run it only with the approval recorded:\n"
    '    python code/final_test_evaluation.py --approved "<name>, <date>"\n'
    "To rehearse without touching the test set:\n"
    "    python code/final_test_evaluation.py --dry-validation")

# Checked before anything heavy is imported, so the refusal cannot be reached late or
# sidestepped by an import failure.
if __name__ == "__main__" and not (
        {"--dry-validation", "--approved"} & set(sys.argv[1:])):
    raise SystemExit(REFUSAL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_train_nov3d as mf
from mf_train_nov3d import read_mf_labels, label_matrix, labelled, fmax
import cc_category_analysis as cca

try:
    from research_paths import ROOT
except ImportError:
    ROOT = Path(os.environ.get("PROTEIN_RESEARCH_ROOT", mf.ROOT))
ROOT = Path(ROOT)

SEEDS = [1, 2, 3, 4, 5]
RUN = "cc_nov3d_run1_group_amp_micro8_lr0.0001_seed{}"
OUT = ROOT / "results" / "cc_test_final"

# Recorded 2026-12-23, before anything was read.
FROZEN = {
    1: "a35bd5945efa14a23a9c2a70a8c1236df68b84d44ee440423df4b2c72a58ec71",
    2: "df8162c5b8140945c4c50629ded7e150495606921b7013315483d9141fa5e16a",
    3: "ecef4006ea990cc7ab915e6eb56c802604eaaa563ed42e5d96a6b707b434c8d7",
    4: "9ff2e2d11b1e098afaf6ff5f8cdb88f426326aba573a4f90b39c93a22e388d4c",
    5: "4228f4b5571e3e3d8cdbc299ec590a35c63c76339033ea94dd2c6df8ff6326c8",
}
VALIDATION_FMAX = {1: 0.3291, 2: 0.3443, 3: 0.3334, 4: 0.3337, 5: 0.3383}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkpoints():
    """Refuse to go on unless every checkpoint is bit for bit the one that was frozen."""
    out = {}
    for s in SEEDS:
        w = ROOT / "results" / RUN.format(s) / "best_model.h5"
        if not w.exists():
            raise SystemExit(f"checkpoint missing: {w}")
        got = sha256(w)
        ok = got == FROZEN[s]
        print(f"  seed {s}: {'OK  ' if ok else 'CHANGED'} {got[:16]}...")
        if not ok:
            raise SystemExit(
                f"seed {s} checkpoint does not match the frozen hash.\n"
                f"  frozen: {FROZEN[s]}\n  now:    {got}\n"
                "Stopping. This is not something to work around: find out what changed.")
        out[s] = got
    return out


def populations(split):
    """The chains to score, their labels, and the training label frequencies."""
    mf.select_run("cc1")
    idx = mf.read_index()
    terms, chain_terms = read_mf_labels("cc")
    ev = idx[idx.split == split].reset_index(drop=True)
    ev = ev[labelled(ev.chain.values, chain_terms)].reset_index(drop=True)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
    assert not (set(ev.chain) & set(tr.chain)), "evaluation and training share chains"
    Y = label_matrix(ev.chain.values, terms, chain_terms)
    Ytr = label_matrix(tr.chain.values, terms, chain_terms)
    print(f"{split}: {len(ev):,} labelled chains, {Y.sum()/len(Y):.2f} labels a chain; "
          f"training {len(tr):,} chains, {len(terms)} terms")
    return ev, Y, Ytr, terms


def baselines(Y, Ytr, terms):
    """Both no-skill references, from training frequencies only."""
    freq = Ytr.mean(0)
    f_freq, c_freq = fmax(Y, np.tile(freq, (len(Y), 1)))
    rng = np.random.default_rng(0)
    f_rand, c_rand = fmax(Y, rng.random(Y.shape).astype(np.float32))
    print(f"  frequency floor {f_freq:.4f} (cut-off {c_freq:.2f});  random {f_rand:.4f}")
    return {"frequency_fmax": round(float(f_freq), 5), "frequency_cutoff": float(c_freq),
            "random_fmax": round(float(f_rand), 5), "random_cutoff": float(c_rand)}, freq


def identity_subsets(ev):
    """The archive's own sequence-identity columns, as masks over the scored chains."""
    f = ROOT / "data" / "raw" / "GeneOntology" / "nrPDB-GO_test.csv"
    if not f.exists():
        return {}
    cut = pd.read_csv(f)
    key = cut.columns[0]
    out = {}
    for col in [c for c in cut.columns if c.startswith("<")]:
        keep = set(cut.loc[cut[col] == 1, key])
        out[col] = np.array([c in keep for c in ev.chain.values])
    return out


def main():
    args = sys.argv[1:]
    dry = "--dry-validation" in args
    approved = ""
    if "--approved" in args:
        approved = args[args.index("--approved") + 1]
    if not dry and not approved:
        raise SystemExit(REFUSAL)

    split = "valid" if dry else "test"
    outdir = (ROOT / "results" / "cc_test_final_DRYRUN") if dry else OUT
    if outdir.exists() and any(outdir.iterdir()) and not dry:
        raise SystemExit(f"{outdir} already holds results. The test set is scored once. Stopping.")

    print("verifying the frozen checkpoints")
    hashes = verify_checkpoints()

    ev, Y, Ytr, terms = populations(split)
    base, freq = baselines(Y, Ytr, terms)

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    mf.NORM, mf.AMP = "group", True
    mf.set_precision()
    model = mf.build_model()
    X = mf.load_maps(ev)

    rows, scores = [], {}
    for s in SEEDS:
        model.load_weights(str(ROOT / "results" / RUN.format(s) / "best_model.h5"))
        P = mf.predict(model, X)
        scores[s] = P
        f, c = fmax(Y, P)
        rows.append({"seed": s, "fmax": round(float(f), 5), "cutoff": float(c),
                     "chains": int(len(Y)), "validation_fmax": VALIDATION_FMAX[s],
                     "sha256": hashes[s]})
        print(f"  seed {s}: Fmax {f:.4f} (cut-off {c:.2f})")

    per_seed = pd.DataFrame(rows)
    vals = per_seed.fmax.values
    summary = {
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approved_by": approved or "DRY RUN on validation - no approval needed",
        "split": split,
        "chains": int(len(Y)),
        "labels_per_chain": round(float(Y.sum() / len(Y)), 3),
        "terms": len(terms),
        "fmax_mean": round(float(vals.mean()), 5),
        "fmax_sd": round(float(vals.std(ddof=1)), 5),
        "fmax_individual": [float(v) for v in vals],
        "validation_mean": 0.3358, "validation_sd": 0.0058,
        **base,
        "checkpoints": hashes,
    }

    # the identity subsets, from the same single pass - no extra reading
    if split == "test":
        for name, mask in identity_subsets(ev).items():
            if mask.sum() < 50:
                continue
            sub = [float(fmax(Y[mask], scores[s][mask])[0]) for s in SEEDS]
            summary[f"subset_{name}"] = {
                "chains": int(mask.sum()),
                "fmax_mean": round(float(np.mean(sub)), 5),
                "fmax_sd": round(float(np.std(sub, ddof=1)), 5),
                "fmax_individual": [round(v, 5) for v in sub]}
            print(f"  identity subset {name}: {mask.sum():,} chains, "
                  f"Fmax {np.mean(sub):.4f} +- {np.std(sub, ddof=1):.4f}")

    outdir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(outdir / "per_seed_fmax.csv", index=False)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(outdir / "scores.npz", Y=Y, chains=ev.chain.values,
                        **{f"seed{s}": scores[s].astype(np.float16) for s in SEEDS})

    # per-term breakdown, the same code the validation analysis used
    names = cca.go_names()
    per = []
    for j, t in enumerate(terms):
        y = Y[:, j]
        r = {"term": t, "name": names.get(t, ""), "chains": int(y.sum()),
             "train_frequency": round(float(freq[j]), 5), "ap_baseline": round(float(y.mean()), 4)}
        aps = [cca.average_precision(y, scores[s][:, j]) for s in SEEDS]
        aps = [a for a in aps if not np.isnan(a)]
        r["ap_mean"] = round(float(np.mean(aps)), 4) if aps else None
        r["ap_sd"] = round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None
        r["ap_lift"] = None if not aps else round(r["ap_mean"] - r["ap_baseline"], 4)
        per.append(r)
    pd.DataFrame(per).to_csv(outdir / "per_term.csv", index=False)

    print(f"\n{split} Fmax {summary['fmax_mean']:.4f} +- {summary['fmax_sd']:.4f} "
          f"over five seeds, against the frequency floor {base['frequency_fmax']:.4f} "
          f"and random {base['random_fmax']:.4f}")
    print("written:", outdir)
    if not dry:
        print("\nThe test set has now been read. It is not to be read again.")


if __name__ == "__main__":
    main()
