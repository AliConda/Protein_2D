"""cc_category_analysis.py - which cell locations the model actually predicts well.

Scores the FIVE saved cell-location checkpoints on the VALIDATION set and breaks the result
down by Gene Ontology term, so the paper can say which locations are easy (nucleus, membrane,
mitochondrion, cytoplasm, extracellular region ...) and which are not.

It trains nothing, changes no configuration, and never touches the test set: it loads
best_model.h5 from each of the five seed folders, predicts the 1,298 labelled validation
chains, and writes tables. Model selection was done long ago on validation, so nothing here
can leak.

  python code/cc_category_analysis.py --dry     # labels, terms and metrics only, no GPU
  python code/cc_category_analysis.py           # the real thing: 5 checkpoints, a few minutes

Output (results/cc_category_analysis/):
  per_term.csv        every one of the 320 terms: name, how many validation chains carry it,
                      average precision and best F1 per seed, and the mean and sd over seeds
  per_term_top.csv    the same, sorted, for the terms with enough chains to be meaningful
  categories.csv      the named locations of interest, mean +- sd over the five seeds
  seed_fmax.csv       each seed's protein-centric Fmax, as a check that the weights loaded
                      correctly (these must match the training logs)
"""
import os, sys, json
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_train_nov3d as mf
from mf_train_nov3d import read_mf_labels, label_matrix, labelled, fmax

try:                                   # the repository copy resolves the root for itself
    from research_paths import ROOT
except ImportError:
    ROOT = Path(os.environ.get("PROTEIN_RESEARCH_ROOT", mf.ROOT))
ROOT = Path(ROOT)
OUT = ROOT / "results" / "cc_category_analysis"
SEEDS = [1, 2, 3, 4, 5]
RUN = "cc_nov3d_run1_group_amp_micro8_lr0.0001_seed{}"
ANNOT = ROOT / "data" / "raw" / "GeneOntology" / "nrPDB-GO_annot.tsv"

# The locations the author asked about, plus the ones a reader will look for. Any that is not in the
# 320-term set is reported as absent rather than quietly dropped.
CATEGORIES = {
    "GO:0005634": "nucleus",
    "GO:0005739": "mitochondrion",
    "GO:0016020": "membrane",
    "GO:0005737": "cytoplasm",
    "GO:0005576": "extracellular region",
    "GO:0005886": "plasma membrane",
    "GO:0005829": "cytosol",
    "GO:0005783": "endoplasmic reticulum",
    "GO:0005840": "ribosome",
    "GO:0005615": "extracellular space",
    "GO:0031224": "intrinsic component of membrane",
    "GO:0005694": "chromosome",
    "GO:0070013": "intracellular organelle lumen",
    "GO:0043226": "organelle",
}


def go_names():
    """term id -> human name, from the annotation file's own GO-names line."""
    lines = open(ANNOT).read().splitlines()
    ids = lines[9].rstrip("\r").split("\t")
    names = lines[11].rstrip("\r").split("\t") if len(lines) > 11 else []
    return dict(zip(ids, names)) if len(names) == len(ids) else {i: "" for i in ids}


def average_precision(y, s):
    """Area under the precision-recall curve for one term, computed from the ranking.
    No scipy or sklearn: this is the standard sum of precision at each positive."""
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s)
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def best_f1(y, s):
    """Best F1 for this term over the same 0.01..1.00 cut-off grid the Fmax code uses."""
    if y.sum() == 0:
        return np.nan, np.nan
    best, cut = 0.0, np.nan
    for t in np.arange(1, 101) / 100:
        p = s >= t
        tp = float((p & (y > 0.5)).sum())
        if tp == 0:
            continue
        f = 2 * tp / (p.sum() + y.sum())
        if f > best:
            best, cut = f, t
    return best, cut


def setup():
    """The validation chains and their labels, exactly as the training runs built them."""
    mf.select_run("cc1")
    idx = mf.read_index()
    terms, chain_terms = read_mf_labels("cc")
    va = idx[idx.split == "valid"].reset_index(drop=True)
    va = va[labelled(va.chain.values, chain_terms)].reset_index(drop=True)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
    assert not (set(va.chain) & set(tr.chain)), "validation and training share chains"
    Yva = label_matrix(va.chain.values, terms, chain_terms)
    Ytr = label_matrix(tr.chain.values, terms, chain_terms)
    print(f"validation {len(va):,} labelled chains, training {len(tr):,}, {len(terms)} terms; "
          f"test set not read")
    return va, Yva, Ytr, terms, go_names()


def predict_all(va):
    """Each seed's saved weights, scored on the validation maps. Returns {seed: scores}."""
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    mf.NORM, mf.AMP = "group", True          # the architecture the checkpoints were trained with
    mf.set_precision()
    model = mf.build_model()
    X = mf.load_maps(va)
    out = {}
    for s in SEEDS:
        w = ROOT / "results" / RUN.format(s) / "best_model.h5"
        if not w.exists():
            print(f"  seed {s}: MISSING {w}"); continue
        model.load_weights(str(w))
        out[s] = mf.predict(model, X)
        print(f"  seed {s}: scored {out[s].shape[0]:,} chains")
    return out


def main(dry=False):
    va, Yva, Ytr, terms, names = setup()
    OUT.mkdir(parents=True, exist_ok=True)
    freq = Ytr.mean(0)                        # the no-skill prediction, for reference

    if dry:
        print("\n--dry: checking the tables and metrics on the frequency baseline only.")
        scores = {0: np.tile(freq, (len(Yva), 1))}
    else:
        scores = predict_all(va)
        if not scores:
            raise SystemExit("no checkpoints found - nothing scored")

    rows = []
    for s, P in scores.items():
        f, cut = fmax(Yva, P)
        rows.append({"seed": s, "fmax": round(float(f), 5), "cutoff": cut,
                     "chains": int((Yva.sum(1) > 0).sum())})
        print(f"  seed {s}: protein-centric Fmax {f:.4f} (cut-off {cut:.2f})")
    pd.DataFrame(rows).to_csv(OUT / "seed_fmax.csv", index=False)

    per = []
    for j, t in enumerate(terms):
        y = Yva[:, j]
        r = {"term": t, "name": names.get(t, ""), "valid_chains": int(y.sum()),
             "train_frequency": round(float(freq[j]), 5)}
        aps, f1s = [], []
        for s, P in scores.items():
            ap = average_precision(y, P[:, j]); f1, c = best_f1(y, P[:, j])
            r[f"ap_seed{s}"] = None if np.isnan(ap) else round(ap, 4)
            r[f"f1_seed{s}"] = None if np.isnan(f1) else round(f1, 4)
            if not np.isnan(ap):
                aps.append(ap); f1s.append(f1)
        r["ap_mean"] = round(float(np.mean(aps)), 4) if aps else None
        r["ap_sd"] = round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None
        r["f1_mean"] = round(float(np.mean(f1s)), 4) if f1s else None
        r["f1_sd"] = round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else None
        # what a no-skill model gets on this term: its share of validation chains
        r["ap_baseline"] = round(float(y.mean()), 4)
        r["ap_lift"] = (None if r["ap_mean"] is None
                        else round(r["ap_mean"] - r["ap_baseline"], 4))
        per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(OUT / "per_term.csv", index=False)
    top = per[per.valid_chains >= 20].sort_values("ap_lift", ascending=False)
    top.to_csv(OUT / "per_term_top.csv", index=False)

    cat = per[per.term.isin(CATEGORIES)].copy()
    cat["location"] = cat.term.map(CATEGORIES)
    missing = sorted(set(CATEGORIES) - set(per.term))
    cat = cat[["location", "term", "name", "valid_chains", "train_frequency",
               "ap_baseline", "ap_mean", "ap_sd", "ap_lift", "f1_mean", "f1_sd"]]
    cat = cat.sort_values("valid_chains", ascending=False)
    cat.to_csv(OUT / "categories.csv", index=False)

    print("\nlocations asked for, average precision (mean over the seeds scored):")
    print(cat.to_string(index=False))
    if missing:
        print("\nnot among the 320 terms, so not scored:",
              ", ".join(f"{m} ({CATEGORIES[m]})" for m in missing))
    print(f"\nterms with at least 20 validation chains: {len(top)} of {len(per)}")
    print("written:", OUT)


if __name__ == "__main__":
    main(dry="--dry" in sys.argv[1:])
