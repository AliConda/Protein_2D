"""
mf_train_nov3d.py  -  first MF (GO molecular function) run on the Nov3D 192 depth maps

Agreed plan (2026-12-15):
  - 489 MF terms -> 489 sigmoid outputs, binary cross-entropy loss, scored with protein-centric Fmax
    (as in DeepFRI / GearNet).
  - 3 ResNets, one per pair of opposite views (x-/x+, y-/y+, z-/z+), 2-channel input each, merged at the end.
  - Input: depth / 192, miss stays -1. No augmentation, no label weighting.
  - Train on train, valid each epoch (keep best model, stop early), test once at the end:
    95% test set (2,991 chains, as TorchDrug) and the full test set (3,415 chains).

Built step by step. Jupyter:
  Step 1, check data and labels load (no GPU, nothing saved):
    %run "code/mf_train_nov3d.py" --check
  Step 2, build the model and try it on 32 real chains (GPU, about a minute, nothing saved):
    %run "code/mf_train_nov3d.py" --model
  Step 3a, rehearsal: 2 epochs on ~2,000 train / ~500 valid chains (a few minutes; results mean nothing):
    %run "code/mf_train_nov3d.py" --quick
  Step 3b, the real training (hours; safe to stop and re-run, it continues):
    %run "code/mf_train_nov3d.py" --train
  Step 4, score the test set once (a few minutes):
    %run "code/mf_train_nov3d.py" --test

Run 2 (agreed 2026-12-15): the same four steps with --run2 added, which only swaps each branch for the
smaller network from the fly study and writes to results/mf_nov3d_run2_small (run 1 is left untouched):
    %run "code/mf_train_nov3d.py" --run2 --model
    %run "code/mf_train_nov3d.py" --run2 --quick
    %run "code/mf_train_nov3d.py" --run2 --train
    %run "code/mf_train_nov3d.py" --run2 --test

Run 3 (agreed 2026-12-15): run 1's network again, with rare MF terms weighted in the loss
(pos_weights(): sqrt of how lopsided each term is, capped at 20). Everything else is run 1.
Results in results/mf_nov3d_run3_weighted; runs 1 and 2 are left untouched.
    %run "code/mf_train_nov3d.py" --run3 --quick
    %run "code/mf_train_nov3d.py" --run3 --train
    %run "code/mf_train_nov3d.py" --run3 --test

Run 4 (agreed 2026-12-15): run 1's network and settings exactly, but on the new maps built with
per-protein ray spacing (data/depth_maps_scaled, each protein filling its own 192 x 192 map), and
with that protein's ray spacing given to the network as an extra input, so absolute size is not lost.
The spacing goes in as log10(spacing) / 0.6 (about -1 to +1 over the real range 0.25 to 4.06 A per
pixel) through a small 16-unit layer, joined to the three branches' features before the output layer.
Results in results/mf_nov3d_run4_scaled; runs 1 to 3 are left untouched. Valid Fmax is the comparison
(run 1: 0.3259); the test set is NOT scored again.
    %run "code/mf_train_nov3d.py" --run4 --check
    %run "code/mf_train_nov3d.py" --run4 --model
    %run "code/mf_train_nov3d.py" --run4 --quick
    %run "code/mf_train_nov3d.py" --run4 --train

CC run 1 (agreed 2026-12-16): the same question asked about WHERE IN THE CELL the protein lives
(GO cellular component: nucleus, mitochondrion, membrane, and so on) instead of what it does.
Same maps (data/depth_maps_192), same three splits, same network: only the label set and the width of
the last layer change (320 cell-location terms instead of 489 function terms). Results in
results/cc_nov3d_run1. The test set is NOT scored (--test is blocked without --force).
By default only chains that actually carry a cell-location label are used (11,300 train / 1,298 valid
of 29,898 / 3,322): in this file an unlabelled chain means "nobody wrote the location down", not
"this protein is nowhere", and for CC that is most of the set. Add --keepall to train on all chains
with the unlabelled ones as all-no, which is what the MF runs did.
    %run "code/mf_train_nov3d.py" --cc1 --check
    %run "code/mf_train_nov3d.py" --cc1 --model
    %run "code/mf_train_nov3d.py" --cc1 --quick
    %run "code/mf_train_nov3d.py" --cc1 --train

Hydrophobicity channel (agreed 2026-12-18): add --hydro to any of the four steps, with or without a
run flag. Each branch then takes 4 channels instead of 2 - the two depth maps plus, for each of the
same two directions, how greasy the amino acid is that the ray stopped on (Kyte-Doolittle / 4.5, -1
where the ray hit nothing). The maps come from data/depth_maps_192_hydro, built by
code/build_depth_hydro_192.py, and results go to a folder with "_hydro" on the end, so the runs
without the flag keep their numbers:
    %run "code/mf_train_nov3d.py" --hydro --check
    %run "code/mf_train_nov3d.py" --hydro --model
    %run "code/mf_train_nov3d.py" --hydro --quick
    %run "code/mf_train_nov3d.py" --hydro --train
    %run "code/mf_train_nov3d.py" --cc1 --hydro --train     (cell location)
Without --hydro nothing at all changes: same 2-channel input, same folders, same numbers.

Notes from step 1 (2026-12-15):
  - 1 MF term has no training chain: kept as one of the 489 outputs, it just can't be learned.
  - 4,941 train / 574 valid chains have no MF label: kept in training (all outputs should be "no"),
    as TorchDrug does. Left out of the valid Fmax, since Fmax only averages over chains with labels
    (DeepFRI's definition). The test set has none.
  - Test chains carry about twice as many labels (8.87 vs 4.26): the benchmark's test chains were picked
    for well-studied proteins. Nothing to change; valid and test Fmax are just not directly comparable.
"""
import sys, os, json, hashlib
os.environ.setdefault("MPLBACKEND", "Agg")     # never open a window
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_paths import ROOT, REPO  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
MAPS = ROOT / "data" / "depth_maps_192"        # run 4 switches this to depth_maps_scaled
GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
ANNOT = GO_DIR / "nrPDB-GO_annot.tsv"
TEST_CUTOFFS = GO_DIR / "nrPDB-GO_test.csv"

# ---------------------------------------------------------------- Experiment 2 (added 2026-12-23)
# A second, independently built split: grouped by sequence family and PDB entry, and stratified so
# that the annotation distributions match across train/valid/test. Approved by the author on 2026-12-23
# as "Design G, 1,000-chain cap". Experiment 1 keeps the DeepFRI/GearNet split and all its results;
# the two are never combined. Selected with --exp2, which only re-labels which chain is in which
# split - the maps, the network, the loss and the Fmax code are exactly those of --cc1.
EXP2_DIR = REPO / "experiment2_grouped_split" / "frozen"
EXP2_MANIFEST = EXP2_DIR / "split_designG.csv"
EXP2_MANIFEST_SHA256 = "4324605744ecf435ef8e9684ffb88cba69148363db7ca55eb336bdf76b0506f6"
EXP2_EXPECTED = {"train": 11225, "valid": 2402, "test": 2386}   # frozen audit, 16,013 chains
EXP2_SPLIT = None          # set by select_run("exp2"); None means Experiment 1 behaviour
N = 192
MISS = -1

# ---------------------------------------------------------------- the hydrophobicity channel
# Added 2026-12-18. With --hydro the network sees, next to each depth map, the Kyte-Doolittle
# hydrophobicity of the amino acid the ray stopped on (built by code/build_depth_hydro_192.py into
# data/depth_maps_192_hydro, one file per depth chunk, same chains in the same positions). Each
# branch's input then has 4 channels instead of 2: depth from minus, depth from plus, greasiness
# from minus, greasiness from plus. Results go to a folder with "_hydro" on the end, so every
# number measured without the flag stays exactly as it was.
#   depth:      value / 192, a miss stays -1          (unchanged)
#   greasiness: value / 4.5 (so -1 to +1), and where the ray missed, or stopped on something with
#               no Kyte-Doolittle value, the stored -1 is kept as -1, marking empty space the same
#               way the depth channel does.
HYDRO = False
HYDRO_MAPS = ROOT / "data" / "depth_maps_192_hydro"
KD_SCALE = 4.5         # Kyte-Doolittle runs -4.5 to +4.5; see code/hydrophobicity.py


def select_hydro():
    """Turns the extra channel on: where the hydrophobicity maps are, and where results go.
    Call after select_run, so it follows whichever maps that run uses."""
    global HYDRO, HYDRO_MAPS, RESULTS
    HYDRO = True
    HYDRO_MAPS = ROOT / "data" / (MAPS.name + "_hydro")
    RESULTS = RESULTS.parent / (RESULTS.name + "_hydro")
    print(f"Hydrophobicity channel ON: maps from {HYDRO_MAPS}, results in {RESULTS}. "
          f"Each branch gets 4 channels (2 depth + 2 greasiness).")
    if not (HYDRO_MAPS / "chunks").is_dir():
        raise SystemExit(f"No hydrophobicity maps at {HYDRO_MAPS}. "
                         f"Build them first with code/build_depth_hydro_192.py --all")


# Which block of the annotation file to read. The file holds three lists of terms and three columns
# of labels: molecular function (what the protein does), biological process, cellular component
# (where in the cell it lives). TASK picks one; "mf" is what runs 1 to 4 used.
TASK = "mf"
TASK_LINE = {"mf": 1, "bp": 5, "cc": 9}       # line (0-based) holding that block's list of term ids
TASK_COL = {"mf": 1, "bp": 2, "cc": 3}        # column of the per-chain rows holding that block's labels
TASK_NAME = {"mf": "molecular function", "bp": "biological process", "cc": "cellular component"}


def read_mf_labels(task=None):
    """Returns (list of term ids, dict chain -> list of term ids) for the current task.
    Named read_mf_labels for history; with TASK = "cc" it reads the cell-location block instead."""
    task = task or TASK
    lines = open(ANNOT).read().splitlines()
    terms = lines[TASK_LINE[task]].split("\t")
    col = TASK_COL[task]
    start = next(i for i, l in enumerate(lines) if l.startswith("### PDB-chain")) + 1
    chain_terms = {}
    for l in lines[start:]:
        if not l.strip():
            continue
        parts = l.split("\t")
        got = parts[col] if len(parts) > col else ""
        chain_terms[parts[0]] = [t for t in got.split(",") if t]
    return terms, chain_terms


def label_matrix(chains, terms, chain_terms):
    """(n chains, len(terms)) float32 matrix of 0/1."""
    col = {t: j for j, t in enumerate(terms)}
    Y = np.zeros((len(chains), len(terms)), np.float32)
    for i, c in enumerate(chains):
        for t in chain_terms.get(c, []):
            if t in col:
                Y[i, col[t]] = 1
    return Y


def labelled(chains, chain_terms):
    """True/False per chain: does this chain carry at least one label for the current task?"""
    return np.array([len(chain_terms.get(c, [])) > 0 for c in chains])


def read_index():
    idx = pd.read_csv(MAPS / "index.csv")
    idx = idx[idx.status == "ok"].reset_index(drop=True)
    if EXP2_SPLIT is not None:
        idx = apply_exp2_split(idx)
    return idx


def apply_exp2_split(idx):
    """Replaces the benchmark's split column with the frozen Experiment 2 assignment and keeps only
    the chains it names. Stops the run if the manifest has changed or the counts do not match the
    audit, so a run can never quietly train on a different split from the one that was approved."""
    if not EXP2_MANIFEST.exists():
        raise SystemExit(f"Experiment 2 split manifest not found: {EXP2_MANIFEST}")
    got = hashlib.sha256(EXP2_MANIFEST.read_bytes()).hexdigest()
    if got != EXP2_MANIFEST_SHA256:
        raise SystemExit(f"Experiment 2 manifest SHA-256 is {got}, expected {EXP2_MANIFEST_SHA256}.\n"
                         f"The approved split is frozen; refusing to train on a changed file.")
    man = pd.read_csv(EXP2_MANIFEST)
    assign = dict(zip(man.chain, man.split))
    missing = [c for c in man.chain if c not in set(idx.chain)]
    if missing:
        raise SystemExit(f"{len(missing)} chains in the manifest have no depth map, e.g. {missing[:5]}")
    out = idx[idx.chain.isin(assign)].copy()
    out["split"] = out.chain.map(assign)
    out = out.reset_index(drop=True)
    counts = {s: int((out.split == s).sum()) for s in ("train", "valid", "test")}
    if counts != EXP2_EXPECTED:
        raise SystemExit(f"Experiment 2 split sizes {counts} do not match the frozen audit {EXP2_EXPECTED}")
    print(f"Experiment 2 split (Design G, frozen {got[:12]}...): "
          f"train {counts['train']:,} / valid {counts['valid']:,} / test {counts['test']:,} "
          f"= {len(out):,} chains. Experiment 1's split is untouched.")
    return out


def test_95_chains():
    t = pd.read_csv(TEST_CUTOFFS)
    return set(t.loc[t["<95%"] == 1, "PDB-chain"])


def check():
    idx = read_index()
    terms, chain_terms = read_mf_labels()
    print(f"{TASK_NAME[TASK]} ({TASK.upper()}) terms: {len(terms)}")
    print(f"Chains with maps: {len(idx):,}")
    missing = (~idx.chain.isin(chain_terms.keys())).sum()
    print(f"Chains with maps but no row in the label file: {missing}")
    unknown = {t for ts in chain_terms.values() for t in ts} - set(terms)
    print(f"Label terms not in the list of {len(terms)}: {len(unknown)}")
    t95 = test_95_chains()
    print()
    print(f"{'split':6} {'chains':>7} {'no label':>12} {'labels/chain':>13}")
    for s in ["train", "valid", "test"]:
        d = idx[idx.split == s]
        Y = label_matrix(d.chain.values, terms, chain_terms)
        print(f"{s:6} {len(d):7,} {int((Y.sum(1) == 0).sum()):12,} {Y.sum(1).mean():13.2f}")
    if RUN != "exp2":
        # the "<95%" column describes the benchmark's own test chains; it says nothing about a
        # newly built split, so it is not printed for Experiment 2.
        d = idx[(idx.split == "test") & idx.chain.isin(t95)]
        print(f"test chains in the 95% set: {len(d):,}  (TorchDrug: 2,991)")

    Ytr = label_matrix(idx.chain[idx.split == "train"].values, terms, chain_terms)
    per_term = Ytr.sum(0)
    print(f"\nTrain chains per term: smallest {int(per_term.min())}, median {int(np.median(per_term))}, "
          f"largest {int(per_term.max())}")

    # What you get without looking at the protein at all, so we know what counts as learning.
    Yva = label_matrix(idx.chain[idx.split == "valid"].values, terms, chain_terms)
    use = labelled(idx.chain[idx.split == "train"].values, chain_terms) if LABELLED_ONLY else slice(None)
    freq = Ytr[use].mean(0)
    f_freq, c_freq = fmax(Yva, np.tile(freq, (len(Yva), 1)))
    f_rand, c_rand = fmax(Yva, np.random.default_rng(0).random(Yva.shape).astype(np.float32))
    print(f"\nValid Fmax without looking at the protein: each term at its training frequency "
          f"{f_freq:.4f} (cut-off {c_freq:.2f}), random scores {f_rand:.4f} (cut-off {c_rand:.2f}). "
          f"Anything above the first number is real learning.")

    row = idx.iloc[0]
    arr = np.load(MAPS / "chunks" / row.chunk_file)["maps"]
    m = arr[int(row.position)]
    print(f"\nOne chunk {row.chunk_file}: array {arr.shape} {arr.dtype}")
    print(f"Chain {row.chain}: maps {m.shape}, values {m.min()} to {m.max()}, "
          f"miss pixels {(m == MISS).mean():.0%}")
    x = np.where(m >= 0, m / N, -1.0)
    print(f"After depth / 192: hit pixels {x[x >= 0].min():.3f} to {x.max():.3f}, misses stay -1")
    if HYDRO:
        hidx = pd.read_csv(HYDRO_MAPS / "index.csv")
        hidx = hidx[hidx.status == "ok"]
        same = len(hidx) == len(idx) and (hidx.chain.values == idx.chain.values).all()
        print(f"\nHydrophobicity maps: {len(hidx):,} chains, "
              f"{'the same chains in the same order as the depth maps' if same else 'DIFFERENT from the depth maps - stop and look'}")
        hits, nov = hidx.hit_rays.sum(), hidx.no_value_rays.sum()
        print(f"Rays that hit the protein: {hits:,}; of those {nov:,} ({100.0 * nov / hits:.4f} %) "
              f"stopped on something with no Kyte-Doolittle value and are -1, like a miss.")
        hm = np.load(HYDRO_MAPS / "chunks" / row.chunk_file)["hydro"][int(row.position)]
        print(f"Chain {row.chain}: hydrophobicity {hm.shape} {hm.dtype}, "
              f"values {hm.min()} to {hm.max()} raw")
        inp = to_inputs(m[None], None, hm[None])[0]
        print(f"Each branch's input becomes {inp.shape[1:]}: depth-, depth+, greasiness-, greasiness+. "
              f"Greasiness channels run {inp[..., 2:].min():+.3f} to {inp[..., 2:].max():+.3f} "
              f"(-1 = miss or no value).")
    if SPACING_IN:
        sp = idx.spacing_A.values
        f = spacing_feature(sp)
        print(f"\nRay spacing: {sp.min():.3f} to {sp.max():.3f} A per pixel (median {np.median(sp):.3f})"
              f" -> extra input {f.min():.2f} to {f.max():.2f} (median {np.median(f):.2f})")
        print(f"Share of map pixels that hit the protein: median {idx.filled_frac.median():.3f}")


# ---------------------------------------------------------------- step 2: the model
# Three ResNet-18s (one per pair of opposite views), each from scratch with a 2-channel input.
# Built like the fly Nov3D model (exp_01 t2_model.py: same block, same 3-branch layout, same
# input scaling idea), but at full ResNet-18 size: 2 blocks per stage, widths 64-128-256-512,
# 7x7 stem + max pool, as in the original ResNet-18.
# Merge: join the 3 x 512 numbers -> dropout 0.5 -> 489 sigmoid outputs.
# Run 2 (agreed 2026-12-15) uses the smaller branch from the fly study instead: 1 block per stage,
# widths 16-32-64-128, 3x3 stem and no max pool (Nov3D exp_01 t2_model.py). Everything else is unchanged,
# so run 1 and run 2 differ only in network size. Pick with --run1 (default) or --run2.
RUNS = {
    "run1": {"widths": (64, 128, 256, 512), "blocks": (2, 2, 2, 2), "big_stem": True,
             "folder": "mf_nov3d_run1", "what": "full ResNet-18 branches"},
    "run2": {"widths": (16, 32, 64, 128), "blocks": (1, 1, 1, 1), "big_stem": False,
             "folder": "mf_nov3d_run2_small", "what": "small branches, as in the fly study"},
    # Run 3 (agreed 2026-12-15): run 1 again, with rare MF terms weighted. Nothing else changes.
    "run3": {"widths": (64, 128, 256, 512), "blocks": (2, 2, 2, 2), "big_stem": True, "weighted": True,
             "folder": "mf_nov3d_run3_weighted", "what": "run 1 branches + label weighting for rare terms"},
    # Run 4 (agreed 2026-12-15): run 1 again, on the per-protein-spacing maps, with the spacing as an
    # extra input. Nothing else changes.
    "run4": {"widths": (64, 128, 256, 512), "blocks": (2, 2, 2, 2), "big_stem": True,
             "maps": "depth_maps_scaled", "spacing_in": True,
             "folder": "mf_nov3d_run4_scaled", "what": "run 1 branches on the per-protein-spacing maps, "
                                                       "spacing given as an extra input"},
    # CC run 1 (agreed 2026-12-16): run 1's network and maps exactly, asking where in the cell the
    # protein lives instead of what it does. Only the labels and the last layer's width change.
    "cc1": {"widths": (64, 128, 256, 512), "blocks": (2, 2, 2, 2), "big_stem": True, "task": "cc",
            "folder": "cc_nov3d_run1", "what": "run 1 branches and maps, predicting the 320 cell-location "
                                               "(GO cellular component) terms"},
    # Experiment 2 (approved 2026-12-23): the cc1 network, maps, loss and Fmax exactly, on the new
    # grouped, label-stratified split. Nothing about the model changes.
    "exp2": {"widths": (64, 128, 256, 512), "blocks": (2, 2, 2, 2), "big_stem": True, "task": "cc",
             "folder": "exp2_cc_designG", "what": "cc1 branches and maps on the Experiment 2 "
                                                  "grouped, label-stratified split (Design G)"},
}
RUN = "run1"
WIDTHS, BLOCKS, BIG_STEM = RUNS[RUN]["widths"], RUNS[RUN]["blocks"], RUNS[RUN]["big_stem"]
WEIGHTED = False
SPACING_IN = False          # run 4: give the network each protein's ray spacing as an extra input
SPACING_UNITS = 16          # size of the little layer the spacing goes through before being joined on
WEIGHT_CAP = 20.0         # a rare term's "yes" examples count up to 20x; see pos_weights()
DROPOUT = 0.5
N_TERMS = 489
LABELLED_ONLY = False     # CC runs: train and check only on chains that carry a label (see the header)


def select_run(name):
    """Switches run (task, network size, label weighting, which maps, spacing input, results folder)."""
    global RUN, WIDTHS, BLOCKS, BIG_STEM, WEIGHTED, SPACING_IN, MAPS, RESULTS, TASK, N_TERMS, LABELLED_ONLY
    global EXP2_SPLIT
    RUN = name
    EXP2_SPLIT = EXP2_MANIFEST if name == "exp2" else None
    c = RUNS[name]
    WIDTHS, BLOCKS, BIG_STEM = c["widths"], c["blocks"], c["big_stem"]
    WEIGHTED = c.get("weighted", False)
    SPACING_IN = c.get("spacing_in", False)
    MAPS = ROOT / "data" / c.get("maps", "depth_maps_192")
    RESULTS = ROOT / "results" / c["folder"]
    TASK = c.get("task", "mf")
    N_TERMS = len(read_mf_labels(TASK)[0])
    LABELLED_ONLY = (TASK != "mf") and ("--keepall" not in sys.argv[1:])
    print(f"{name}: {c['what']}, maps from {MAPS}, results in {RESULTS}")
    print(f"Task: {TASK_NAME[TASK]} ({TASK.upper()}), {N_TERMS} terms -> {N_TERMS} outputs."
          + ("  Only chains that carry a label are used."
             if LABELLED_ONLY else "  All chains are used (unlabelled ones as all-no)."))


# ---------------------------------------------------------------- matching the 3D control
# Added 2026-12-18, all off by default: without these flags this file behaves exactly as it did
# for runs 1 to 4, cc1 and the hydro runs, and writes to the same folders.
#   --seed N       fixes weight initialisation, dropout and shuffling, and writes to a folder
#                  ending _seedN. The original runs set no seed, so they cannot be reproduced;
#                  seeded re-runs are what the 3D comparison is averaged against.
#   --micro N      trains with micro-batches of N and gradient accumulation up to BATCH, so the
#                  2D model normalises over the same number of examples as the 3D model, which
#                  can only fit 8 grids at a time. Same gradient, same effective batch of 32.
#   --norm group   swaps every batch normalisation for the batch-independent group
#                  normalisation in norm_layers.py. Use it in BOTH models or neither.
# See code/train_voxel_3d.py for why these exist.
NORM = "batch"
NORM_GROUPS = 32
AMP = False             # --amp: mixed precision. Use it in BOTH models or neither (see --norm).
SEED = None
MICRO = None            # None = one batch of BATCH, as before


def norm_layer():
    from norm_layers import make_norm
    return make_norm(NORM, groups=NORM_GROUPS)()


from gpu_watch import spill_line_mb      # noqa: E402  (kept next to SPILL_WARN_MB's use)
import runstatus
import stopping
from warmup import LinearWarmup                        # noqa: E402


def set_precision():
    """Mixed precision, if asked for. Must run before the model is built."""
    import tensorflow as tf
    if AMP:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision ON: float16 maths, float32 weights, float32 output. "
              "This changes the arithmetic - the 3D model must use --amp too.")


def set_seeds(seed):
    """Fixes weight initialisation, dropout and shuffling. Call before the model is built."""
    import random
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Seed {seed} set for python, numpy and tensorflow (weights, dropout and shuffling).")


def live_lr(optimizer):
    """The learning rate in force right now. With a warm-up schedule this changes every update,
    so the log must read it from the optimiser rather than repeat the target."""
    inner = getattr(optimizer, "inner_optimizer", optimizer)
    lr = inner.learning_rate
    try:
        return float(lr(inner.iterations))        # a schedule
    except TypeError:
        return float(lr)                          # a plain number

def run_folder():
    """results/<folder>[_group][_microN][_seedN]: the defaults keep the original folder name,
    so no existing run is ever overwritten."""
    bits = [RESULTS.name]
    if NORM != "batch":
        bits.append(NORM)
    if AMP:
        bits.append("amp")
    if MICRO:
        bits.append(f"micro{MICRO}")
    if LR != 1e-3:                       # the learning rate is part of the configuration, so it
        bits.append(f"lr{LR:g}")         # belongs in the folder name: nothing can collide
    if MAX_EPOCHS != 50:
        bits.append(f"ep{MAX_EPOCHS}")
    if WARMUP:
        bits.append(f"warm{WARMUP}")
    if TRAIN_N:
        bits.append(f"n{TRAIN_N}")
    if SEED is not None:
        bits.append(f"seed{SEED}")
    return RESULTS.parent / "_".join(bits)


def res_block(x, filters, stride):
    """conv 3x3 -> norm -> ReLU -> conv 3x3 -> norm, + shortcut (1x1 conv when the size changes), ReLU.
    Same as the fly t2_model.py block. norm_layer() is BatchNormalization unless --norm group."""
    from tensorflow.keras import layers
    s = x
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = norm_layer()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = norm_layer()(x)
    if stride != 1 or s.shape[-1] != filters:
        s = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(s)
        s = norm_layer()(s)
    return layers.Activation("relu")(layers.Add()([x, s]))


def resnet18_branch(inp, name):
    from tensorflow.keras import layers
    k = 7 if BIG_STEM else 3
    x = layers.Conv2D(WIDTHS[0], k, strides=2, padding="same", use_bias=False, name=f"{name}_stem")(inp)
    x = norm_layer()(x)
    x = layers.Activation("relu")(x)
    if BIG_STEM:
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    for i, (w, nb) in enumerate(zip(WIDTHS, BLOCKS)):
        for b in range(nb):
            x = res_block(x, w, 2 if (b == 0 and i > 0) else 1)
    return layers.GlobalAveragePooling2D(name=f"{name}_features")(x)


def build_model():
    from tensorflow.keras import layers, Model
    chans = 4 if HYDRO else 2          # depth from both sides, plus greasiness from both with --hydro
    ins = [layers.Input((N, N, chans), name=f"{a}_pair") for a in "xyz"]
    feats = [resnet18_branch(i, f"resnet_{a}") for i, a in zip(ins, "xyz")]
    if SPACING_IN:                                             # run 4: how big the protein really is
        sp_in = layers.Input((1,), name="spacing")
        ins = ins + [sp_in]
        feats = feats + [layers.Dense(SPACING_UNITS, activation="relu", name="spacing_features")(sp_in)]
    h = layers.Concatenate(name="merge")(feats)
    h = layers.Dropout(DROPOUT)(h)
    out = layers.Dense(N_TERMS, activation="sigmoid", dtype="float32", name="mf_scores")(h)
    return Model(ins, out, name="three_resnet18_mf")


def spacing_feature(spacing):
    """Ray spacing in A per pixel -> one number per protein, about -1 to +1 over the real range
    (0.25 to 4.06 A per pixel). log10 because the range is a factor of 16, not a small difference."""
    return (np.log10(np.asarray(spacing, np.float32)) / 0.6).reshape(-1, 1).astype(np.float32)


def to_inputs(batch, spacing=None, hydro=None):
    """(b, 6, 192, 192) int16 maps -> 3 float32 arrays (b, 192, 192, 2): depth / 192, miss stays -1.
    Run 4 adds a 4th input, (b, 1), holding that protein's ray spacing.
    With --hydro each of the 3 arrays has 2 more channels, (b, 192, 192, 4): the greasiness of the
    residue each ray stopped on, divided by 4.5, with -1 (miss, or no value) kept as -1."""
    x = np.where(batch >= 0, batch.astype(np.float32) / N, -1.0).astype(np.float32)
    x = x.transpose(0, 2, 3, 1)                                # channels last
    out = [x[..., 0:2], x[..., 2:4], x[..., 4:6]]
    if HYDRO:
        if hydro is None:
            raise ValueError("--hydro needs the hydrophobicity maps of each chain (load_hydro)")
        h = np.where(batch >= 0, hydro.astype(np.float32) / KD_SCALE, -1.0).astype(np.float32)
        # A ray can hit the protein and still have no value (it stopped on a ligand, a metal, UNK):
        # the build stores -1 there as well, and it is kept as -1, not divided. No real
        # Kyte-Doolittle value is exactly -1.0 (the nearest are TRP -0.9 and TYR -1.3), so this
        # never catches a real residue.
        h = np.where(hydro.astype(np.float32) == MISS, -1.0, h)
        h = h.transpose(0, 2, 3, 1)
        out = [np.concatenate([x[..., i:i + 2], h[..., i:i + 2]], axis=-1) for i in (0, 2, 4)]
    if SPACING_IN:
        if spacing is None:
            raise ValueError("run 4 needs the ray spacing of each chain (index.csv column spacing_A)")
        out.append(spacing_feature(spacing))
    return out


def model_check(batch=32):
    """Build the model, run it on real chains, and do one learning step to check GPU memory.
    The step's weights are thrown away; nothing is saved."""
    import time
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    set_precision()
    m = build_model()
    print(f"Trainable numbers (weights): {m.count_params():,}")

    idx = read_index()
    terms, chain_terms = read_mf_labels()
    rows = idx[idx.split == "train"].iloc[:batch]
    arr = np.load(MAPS / "chunks" / rows.chunk_file.iloc[0])["maps"]
    X = arr[rows.position.astype(int).values]
    H = load_hydro(rows)
    SP = rows.spacing_A.values if SPACING_IN else None
    Y = label_matrix(rows.chain.values, terms, chain_terms)
    print(f"Real batch: {X.shape} maps, {Y.shape} labels")
    if SPACING_IN:
        f = spacing_feature(SP)
        print(f"Ray spacing of these chains: {SP.min():.3f} to {SP.max():.3f} A per pixel "
              f"-> extra input {f.min():.2f} to {f.max():.2f}")

    if HYDRO:
        g = to_inputs(X[:4], SP[:4] if SPACING_IN else None, H[:4])[0]
        print(f"Each branch's input: {g.shape[1:]} (depth-, depth+, greasiness-, greasiness+); "
              f"greasiness channels run {g[..., 2:].min():+.3f} to {g[..., 2:].max():+.3f}")
    p = m.predict(to_inputs(X[:4], SP[:4] if SPACING_IN else None, H[:4] if HYDRO else None), verbose=0)
    print(f"Untrained output for 4 chains: shape {p.shape}, values {p.min():.3f} to {p.max():.3f} (about 0.5 = no idea yet)")

    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    t = time.time()
    loss = m.train_on_batch(to_inputs(X, SP, H), Y)
    print(f"One learning step on {batch} chains: loss {loss:.3f}, {time.time() - t:.1f} s (first step is slow, it sets up the GPU)")
    t = time.time()
    loss = m.train_on_batch(to_inputs(X, SP, H), Y)
    dt = time.time() - t
    print(f"Second step: loss {loss:.3f}, {dt:.2f} s")
    mem = tf.config.experimental.get_memory_info("GPU:0")
    print(f"GPU memory peak: {mem['peak'] / 1e9:.1f} GB")
    steps = int(np.ceil((idx.split == "train").sum() / batch))
    print(f"Rough time per epoch (one pass over the {steps:,} training batches): {steps * dt / 60:.0f} min")


# ---------------------------------------------------------------- step 3: training
# Batch 32 (step 2: 2.2 GB GPU peak, ~0.2 s per step). Adam, learning rate 0.001 (as in the fly runs).
# One epoch = one pass over all 29,898 training chains. After each epoch: Fmax on valid.
# Keep the weights with the best valid Fmax; stop after PATIENCE epochs without a better one, or at MAX_EPOCHS.
# Saved every epoch, so a stopped run continues where it left off when started again.
BATCH = 32
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 15          # was 6 until 2026-12-15: the valid Fmax swings a lot epoch to epoch, and 6 was

# --lr X and --max-epochs N: set from the command line so a short validation run and a full run
# use the same code path and the same log format, with only these two numbers different.
if "--lr" in sys.argv[1:]:
    LR = float(sys.argv[1:][sys.argv[1:].index("--lr") + 1])
if "--max-epochs" in sys.argv[1:]:
    MAX_EPOCHS = int(sys.argv[1:][sys.argv[1:].index("--max-epochs") + 1])
if "--patience" in sys.argv[1:]:
    PATIENCE = int(sys.argv[1:][sys.argv[1:].index("--patience") + 1])
WARMUP = 0
if "--warmup" in sys.argv[1:]:
    WARMUP = int(sys.argv[1:][sys.argv[1:].index("--warmup") + 1])
TRAIN_N = 0
if "--train-n" in sys.argv[1:]:
    TRAIN_N = int(sys.argv[1:][sys.argv[1:].index("--train-n") + 1])

                       # stopping runs before the stretch where run 1 climbed (epochs 14-27).
GROUP = 20             # chunks read together (about 2,000 chains) and shuffled, so batches mix chunks
RESULTS = ROOT / "results" / "mf_nov3d_run1"
SPILL_WARN_MB = 9000   # replaced at run time by gpu_watch.spill_line_mb(), which sets it from
                       # the memory actually free on the card (see code/gpu_watch.py)


def fmax(Y, P):
    """Protein-centric Fmax (DeepFRI / CAFA). Only chains with at least one label count.
    For each cut-off t = 0.01 ... 1.00: a term is "predicted" if its score >= t.
      precision = average over chains with at least one predicted term of (right predictions / predictions)
      recall    = average over all chains of (right predictions / true labels)
      F = 2 * precision * recall / (precision + recall).  Fmax = the best F over all cut-offs."""
    keep = Y.sum(1) > 0
    Y, P = Y[keep] > 0.5, P[keep]
    best, best_t = 0.0, 0.0
    for t in np.arange(1, 101) / 100:
        pred = P >= t
        n_pred = pred.sum(1)
        tp = (pred & Y).sum(1)
        has = n_pred > 0
        if not has.any():
            continue
        prec = (tp[has] / n_pred[has]).mean()
        rec = (tp / Y.sum(1)).mean()
        if prec + rec > 0:
            f = 2 * prec * rec / (prec + rec)
            if f > best:
                best, best_t = f, t
    return best, best_t


def pos_weights(Ytr):
    """Run 3: how much each term's "yes" examples count. sqrt of (no's / yes's), capped at WEIGHT_CAP.
    A term on 1 protein in 100 -> 10; the cap keeps the few very rarest from swamping the rest.
    A term with no training chain gets 1 (nothing to learn either way)."""
    pos = Ytr.sum(0)
    neg = len(Ytr) - pos
    w = np.ones(Ytr.shape[1], np.float32)
    ok = pos > 0
    w[ok] = np.minimum(np.sqrt(neg[ok] / pos[ok]), WEIGHT_CAP)
    return w.astype(np.float32)


def weighted_bce(w):
    """Binary cross-entropy with each term's "yes" examples weighted by w. "No" examples keep weight 1."""
    import tensorflow as tf
    wt = tf.constant(w)
    def loss(y_true, y_pred):
        p = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        per_term = -(wt * y_true * tf.math.log(p) + (1 - y_true) * tf.math.log(1 - p))
        return tf.reduce_mean(per_term, axis=-1)
    return loss


def load_maps(rows):
    """All maps for these rows (keeps row order). (n, 6, 192, 192) int16."""
    out = np.empty((len(rows), 6, N, N), np.int16)
    pos = np.arange(len(rows))
    for cf, g in rows.assign(_i=pos).groupby("chunk_file"):
        arr = np.load(MAPS / "chunks" / cf)["maps"]
        out[g._i.values] = arr[g.position.astype(int).values]
    return out


def load_hydro(rows):
    """The matching hydrophobicity maps (same chunk files, same positions), or None without
    --hydro. (n, 6, 192, 192) float16, raw Kyte-Doolittle, -1 where the ray hit nothing."""
    if not HYDRO:
        return None
    out = np.empty((len(rows), 6, N, N), np.float16)
    pos = np.arange(len(rows))
    for cf, g in rows.assign(_i=pos).groupby("chunk_file"):
        arr = np.load(HYDRO_MAPS / "chunks" / cf)["hydro"]
        out[g._i.values] = arr[g.position.astype(int).values]
    return out


def train_batches(rows, Y, rng):
    """Yields (inputs, labels, first, last) for one epoch. Chunks are visited in random order,
    GROUP at a time; the ~2,000 chains of a group are shuffled together. Runs in a background
    thread (see prefetch).

    Without --micro the step is BATCH chains and first = last = True, so every batch is its own
    update, exactly as before. With --micro N the step is N chains and first/last mark where an
    accumulation window of BATCH // N micro-batches begins and ends."""
    step = MICRO or BATCH
    accum = max(1, BATCH // step) if MICRO else 1
    chunks = rows.chunk_file.unique()
    rng.shuffle(chunks)
    sp_all = rows.spacing_A.values if SPACING_IN else None
    k = 0
    for g in range(0, len(chunks), GROUP):
        sel = np.where(rows.chunk_file.isin(chunks[g:g + GROUP]).values)[0]
        X = load_maps(rows.iloc[sel])
        H = load_hydro(rows.iloc[sel])
        order = rng.permutation(len(sel))
        for s in range(0, len(order), step):
            o = order[s:s + step]
            yield (to_inputs(X[o], sp_all[sel[o]] if SPACING_IN else None,
                             H[o] if HYDRO else None), Y[sel[o]],
                   k % accum == 0, k % accum == accum - 1)
            k += 1


def prefetch(gen, size=8):
    """Reads the next batches from disk while the GPU is busy."""
    import threading, queue
    q = queue.Queue(size)
    def work():
        for item in gen:
            q.put(item)
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


def predict(model, X, spacing=None, hydro=None):
    return np.concatenate([model.predict_on_batch(
        to_inputs(X[s:s + 64], spacing[s:s + 64] if SPACING_IN else None,
                  hydro[s:s + 64] if HYDRO else None)) for s in range(0, len(X), 64)])


def train(quick=False):
    import time
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    global SPILL_WARN_MB
    SPILL_WARN_MB = spill_line_mb()
    set_precision()
    if SEED is not None:
        set_seeds(SEED)
    out = run_folder() / ("quick_test" if quick else "")
    out.mkdir(parents=True, exist_ok=True)
    idx = read_index()
    terms, chain_terms = read_mf_labels()
    tr = idx[idx.split == "train"].reset_index(drop=True)
    va = idx[idx.split == "valid"].reset_index(drop=True)
    if LABELLED_ONLY:
        n0 = len(tr), len(va)
        tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
        va = va[labelled(va.chain.values, chain_terms)].reset_index(drop=True)
        print(f"Using only chains with a {TASK.upper()} label: train {len(tr):,} of {n0[0]:,}, "
              f"valid {len(va):,} of {n0[1]:,}.")
    if len(tr) < 1000:
        raise SystemExit(f"Only {len(tr)} training chains have a label - something is wrong with the "
                         f"label loading; stopping before the GPU is touched.")
    max_epochs, patience = MAX_EPOCHS, PATIENCE
    if quick:                                               # small, fast rehearsal: results mean nothing
        tr = tr[tr.chunk_file.isin(sorted(tr.chunk_file.unique())[:20])].reset_index(drop=True)
        va = va[va.chunk_file.isin(sorted(va.chunk_file.unique())[:5])].reset_index(drop=True)
        max_epochs = 2
    Ytr = label_matrix(tr.chain.values, terms, chain_terms)
    Yva = label_matrix(va.chain.values, terms, chain_terms)

    # The no-skill baseline this run has to clear before stopping is even considered.

    # The author's requirement: the validation set must share no chain with the training set.
    if TRAIN_N:
        # RULE: a seeded random sample of the label-filtered training index, so the subset is
        # representative of the full set's label frequencies rather than an artefact of its order.
        tr = tr.sample(n=TRAIN_N, random_state=1).sort_index()
        Ytr = label_matrix(tr.chain.values, terms, chain_terms)
        print(f"Training on a fixed subset of {len(tr):,} chains "
              f"(tr.sample(n={TRAIN_N}, random_state=1)); validation set unchanged.")

    _ov = set(tr.chain.values) & set(va.chain.values)
    if _ov:
        raise SystemExit(f"train and valid share {len(_ov)} chains, e.g. {sorted(_ov)[:3]} - "
                         f"refusing to run")
    print(f"Train and validation are disjoint: {len(tr):,} and {len(va):,} chains, no overlap.")
    FLOOR = stopping.frequency_floor(Ytr, Yva, fmax)
    print(f"Frequency floor on the validation set: Fmax {FLOOR:.4f}. "
          f"Stopping is blocked until the run beats it by 0.01 and its prediction spread "
          f"rises to ten times its lowest value.")
    print(f"Train {len(tr):,} chains, valid {len(va):,} chains (valid Fmax uses the "
          f"{int((Yva.sum(1) > 0).sum()):,} with labels). "
          + (f"{BATCH // MICRO} x {MICRO} = {BATCH} effective batch" if MICRO else f"Batch {BATCH}")
          + f", {NORM} normalisation, up to {max_epochs} epochs, "
          f"stop after {patience} without a better valid Fmax." + ("  QUICK TEST" if quick else ""))
    # A fixed slice of the training chains, scored each epoch so the monitor can show training
    # Fmax next to validation Fmax. The same chains every epoch, and the same size as the
    # validation set, so the two numbers are comparable.
    tr_sample = tr.iloc[:len(va)].reset_index(drop=True)
    Ytr_sample = label_matrix(tr_sample.chain.values, terms, chain_terms)

    t0 = time.time()
    Xva = load_maps(va)
    Xtr_sample = load_maps(tr_sample)
    Htr_sample = load_hydro(tr_sample)
    SPtr_sample = tr_sample.spacing_A.values if SPACING_IN else None
    Hva = load_hydro(va)
    SPva = va.spacing_A.values if SPACING_IN else None
    print(f"Valid maps loaded: {(Xva.nbytes + (Hva.nbytes if HYDRO else 0)) / 1e9:.1f} GB in memory, "
          f"{time.time() - t0:.0f} s")
    if SPACING_IN:
        print(f"Ray spacing given to the network as an extra input "
              f"(valid chains: {SPva.min():.3f} to {SPva.max():.3f} A per pixel).")

    if WEIGHTED:
        w = pos_weights(Ytr)
        loss_fn = weighted_bce(w)
        print(f"Label weighting on: weight for a term's 'yes' examples runs {w.min():.1f} to {w.max():.1f} "
              f"(median {np.median(w):.1f}, capped at {WEIGHT_CAP:.0f}). "
              f"Loss numbers are NOT comparable with run 1; compare Fmax only.")
    else:
        loss_fn = "binary_crossentropy"
    model = build_model()
    opt = tf.keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    model.compile(optimizer=opt, loss=loss_fn)
    # With --micro the update is built from the shared accumulation step, the same one the 3D
    # model uses, so the two reach their batch of 32 by identical arithmetic.
    accum = max(1, BATCH // MICRO) if MICRO else 1
    if MICRO:
        from accum import make_accum_step
        loss_callable = (loss_fn if callable(loss_fn) else tf.keras.losses.binary_crossentropy)
        # compile() already wraps the optimiser in a LossScaleOptimizer under the mixed
        # precision policy, so reuse that one: a second wrapper would scale with its own
        # independent scale and the two would fight.
        step_opt = model.optimizer if AMP else opt
        step_fn = make_accum_step(model, step_opt, loss_callable, accum)
    ckpt = tf.train.Checkpoint(model=model,
                               optimizer=(step_opt if MICRO and AMP else opt))
    manager = tf.train.CheckpointManager(ckpt, str(out / "last_epoch"), max_to_keep=1)
    log_file = out / "training_log.csv"
    log = pd.read_csv(log_file).to_dict("records") if log_file.exists() else []
    if log and manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        print(f"Continuing after epoch {len(log)} (best valid Fmax so far {max(r['valid_fmax'] for r in log):.4f})")

    (out / "settings.json").write_text(json.dumps(
        {"seed": SEED, "norm": NORM, "norm_groups": NORM_GROUPS, "amp": AMP, "micro": MICRO, "accum": accum,
         "batch": BATCH, "lr": LR, "warmup_updates": WARMUP, "train_n": TRAIN_N, "max_epochs": max_epochs, "patience": patience, "run": RUN,
         "task": TASK, "n_terms": N_TERMS, "labelled_only": LABELLED_ONLY, "hydro": HYDRO,
         "weights": int(model.count_params()), "maps": str(MAPS)}, indent=1))

    runstatus.write(out, script="mf_train_nov3d.py", model="2d", stage="starting",
                    epoch=len(log), total_epochs=max_epochs, seed=SEED, lr=LR, norm=NORM,
                    amp=AMP, task=TASK, run=RUN, message="model built, beginning", level="info")

    best = max((r["valid_fmax"] for r in log), default=-1.0)
    since_best = len(log) - 1 - max(range(len(log)), key=lambda i: log[i]["valid_fmax"]) if log else 0
    rng = np.random.default_rng(len(log))
    for epoch in range(len(log) + 1, max_epochs + 1):
        stop_now, stop_why, stop_info = stopping.verdict(
            log, FLOOR, patience=patience, max_epochs=max_epochs)
        if stop_now:
            print(f"  stopping: {stop_why}")
            runstatus.note(run_folder(), f"stopping: {stop_why}",
                           level="info", **stop_info)
            break
        if SEED is not None:            # seeded runs shuffle reproducibly, even after a restart
            rng = np.random.default_rng(SEED * 10_000 + epoch)
        tf.config.experimental.reset_memory_stats("GPU:0")
        t = time.time()
        losses, step_times, load_sec = [], [], 0.0
        tlast = time.time()
        for x, y, first, last in prefetch(train_batches(tr, Ytr, rng)):
            load_sec += time.time() - tlast
            ts = time.time()
            losses.append(float(step_fn(x, y, first, last)) if MICRO
                          else float(model.train_on_batch(x, y)))
            step_times.append(time.time() - ts)
            tlast = time.time()
        Pva = predict(model, Xva, SPva, Hva)
        vloss = float(tf.reduce_mean((weighted_bce(pos_weights(Ytr)) if WEIGHTED
                                      else tf.keras.losses.binary_crossentropy)(Yva, Pva)))
        f, cut = fmax(Yva, Pva)
        Ptr = predict(model, Xtr_sample, SPtr_sample, Htr_sample)
        f_tr, _ = fmax(Ytr_sample, Ptr)
        diversity = float(Pva.std(0).mean())      # collapses towards 0 if the model ignores input
        improved = f > best
        if improved:
            best, since_best = f, 0
            model.save_weights(str(out / "best_model.h5"))
        else:
            since_best += 1
        mem = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e6
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5), "valid_loss": round(vloss, 5),
                    "valid_fmax": round(f, 5), "best_cutoff": cut, "minutes": round((time.time() - t) / 60, 2),
                    "gpu_peak_MB": round(mem, 1), "spill": int(mem > SPILL_WARN_MB),
                    "sec_per_step": round(float(np.median(step_times)), 4),
                    "load_sec": round(load_sec, 1),
                    "train_fmax": round(f_tr, 5), "pred_diversity": round(diversity, 6),
                    "lr": round(live_lr(step_opt if MICRO else opt), 8)})
        _s, _w, _i = stopping.verdict(log, FLOOR, patience=patience, max_epochs=max_epochs)
        log[-1]["escaped_plateau"] = _i.get("escaped_plateau")
        log[-1]["fmax_trend"] = _i.get("fmax_trend_per_epoch")
        log[-1]["floor"] = _i.get("floor")
        pd.DataFrame(log).to_csv(log_file, index=False)
        manager.save()
        done = len(log)
        per = float(np.mean([r["minutes"] for r in log]))
        runstatus.write(out, script="mf_train_nov3d.py", model="2d", stage="training",
                        epoch=epoch, total_epochs=max_epochs, seed=SEED, lr=LR, norm=NORM,
                        amp=AMP, micro=MICRO or BATCH, accum=accum, effective_batch=BATCH,
                        task=TASK, run=RUN, hydro=HYDRO,
                        train_chains=len(tr), valid_chains=len(va),
                        train_loss=log[-1]["train_loss"], valid_loss=round(vloss, 5),
                        train_fmax=round(f_tr, 5), valid_fmax=round(f, 5), best_fmax=round(best, 5),
                        epochs_since_best=since_best, patience=patience,
                        min_per_epoch=round(per, 2),
                        est_minutes_left=round(per * max(0, min(max_epochs - done,
                                                               patience - since_best)), 1),
                        gpu_peak_MB=round(mem, 1), spill=int(mem > SPILL_WARN_MB),
                        pred_diversity=round(diversity, 6),
                        message=("peak memory is over the spill line - the run is using system RAM"
                                 if mem > SPILL_WARN_MB else
                                 "predictions barely vary between proteins - check it is learning"
                                 if diversity < 1e-4 else "running normally"),
                        level=("error" if mem > SPILL_WARN_MB else
                               "warning" if diversity < 1e-4 else "info"))
        print(f"epoch {epoch:2d}: train loss {log[-1]['train_loss']:.4f}, valid loss {vloss:.4f}, "
              f"valid Fmax {f:.4f} (cut-off {cut:.2f}){'  * best, saved' if improved else ''}  "
              f"{log[-1]['minutes']:.1f} min, GPU peak {mem:,.0f} MB"
              + ("  SPILLING TO SYSTEM RAM" if mem > SPILL_WARN_MB else ""))
    runstatus.write(out, stage="finished", message=f"done, best valid Fmax {best:.4f}",
                    level="info", best_fmax=round(best, 5), est_minutes_left=0)
    print(f"\nDone. Best valid Fmax {best:.4f}. Best weights: {out / 'best_model.h5'}. "
          f"Log: {log_file}. Total {(time.time() - t0) / 60:.0f} min this session.")


# ---------------------------------------------------------------- step 4: test scoring (run once)
def test_score():
    """Loads the best saved weights and scores the test set once.
    Reports Fmax on the 95% test set and on the full test set, and saves every chain's scores."""
    import time
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if RUN == "exp2" and "--final-test" not in sys.argv[1:]:
        print("The Experiment 2 test set has never been scored and is held for the single final\n"
              "evaluation described in experiment2_grouped_split/TRAINING_PROTOCOL.md.\n"
              "Scoring it requires --final-test, and only after all five seeds have finished and\n"
              "the checkpoints have been frozen with their hashes recorded.")
        return
    if RUN in ("run4", "cc1") and "--force" not in sys.argv[1:]:
        print(f"{RUN} is not meant to be scored on the test set: the GO test set has been used once already\n"
              "(run 1) and we agreed to compare runs on valid Fmax and keep the test set for the end.\n"
              "Add --force if you really mean to score it.")
        return
    weights = run_folder() / "best_model.h5"
    if not weights.exists():
        print(f"No trained model at {weights}. Run --train first."); return
    idx = read_index()
    terms, chain_terms = read_mf_labels()
    te = idx[idx.split == "test"].reset_index(drop=True)
    Yte = label_matrix(te.chain.values, terms, chain_terms)
    log = pd.read_csv(run_folder() / "training_log.csv")
    best_row = log.loc[log.valid_fmax.idxmax()]
    print(f"Best model: epoch {int(best_row.epoch)}, valid Fmax {best_row.valid_fmax:.4f}")

    model = build_model()
    model.load_weights(str(weights))
    t = time.time()
    X = load_maps(te)
    P = predict(model, X, te.spacing_A.values if SPACING_IN else None, load_hydro(te))
    print(f"Scored {len(te):,} test chains in {time.time() - t:.0f} s")

    if RUN == "exp2":
        # the "<95%" column of nrPDB-GO_test.csv describes the benchmark's own test chains and has
        # no meaning for a new split, so only the full test set is scored here.
        in95 = np.zeros(len(te), dtype=bool)
        f_all, cut_all = fmax(Yte, P)
        f_95, cut_95 = float("nan"), float("nan")
    else:
        t95 = test_95_chains()
        in95 = te.chain.isin(t95).values
        f_all, cut_all = fmax(Yte, P)
        f_95, cut_95 = fmax(Yte[in95], P[in95])
    print(f"\nTEST Fmax, 95% set ({int(in95.sum()):,} chains): {f_95:.4f}  (cut-off {cut_95:.2f})")
    print(f"TEST Fmax, full set ({len(te):,} chains): {f_all:.4f}  (cut-off {cut_all:.2f})")
    print("For comparison: " + ("GearNet-Edge 0.45, best published 0.51 (CC)" if TASK == "cc"
                               else "GearNet-Edge 0.58, DeepFRI 0.54 (published, MF)"))

    out = run_folder() / "test_scores.npz"
    np.savez_compressed(out, chains=te.chain.values, terms=np.array(terms), scores=P.astype(np.float16), labels=Yte.astype(np.int8))
    pd.DataFrame([{"set": "test_95", "n_chains": int(in95.sum()), "fmax": round(f_95, 5), "cutoff": cut_95},
                  {"set": "test_full", "n_chains": len(te), "fmax": round(f_all, 5), "cutoff": cut_all},
                  {"set": "valid_best_epoch", "n_chains": int((label_matrix(idx.chain[idx.split == 'valid'].values, terms, chain_terms).sum(1) > 0).sum()),
                   "fmax": float(best_row.valid_fmax), "cutoff": float(best_row.best_cutoff)}]
                 ).to_csv(run_folder() / "test_fmax.csv", index=False)
    print(f"\nSaved: {run_folder() / 'test_fmax.csv'} (the scores above) and {out} (every chain's {N_TERMS} scores)")


if __name__ == "__main__":
    for r in RUNS:
        if f"--{r}" in sys.argv[1:]:
            select_run(r)
    if "--hydro" in sys.argv[1:]:
        select_hydro()
    _a = sys.argv[1:]
    if "--norm" in _a:
        NORM = _a[_a.index("--norm") + 1]
        if NORM not in ("batch", "group"):
            raise SystemExit("--norm takes 'batch' or 'group'")
    if "--micro" in _a:
        MICRO = int(_a[_a.index("--micro") + 1])
    if "--amp" in _a:
        AMP = True
    if "--seed" in _a:
        SEED = int(_a[_a.index("--seed") + 1])
    if NORM != "batch" or MICRO or AMP or SEED is not None:
        print(f"Matched-comparison settings: normalisation {NORM}, micro-batch {MICRO or BATCH} "
              f"(effective batch {BATCH}), seed {SEED}. Results in {run_folder()}.")
    if "--check" in sys.argv[1:]:
        check()
    elif "--model" in sys.argv[1:]:
        model_check()
    elif "--quick" in sys.argv[1:]:
        train(quick=True)
    elif "--train" in sys.argv[1:]:
        train()
    elif "--test" in sys.argv[1:]:
        test_score()
    else:
        print(__doc__)
