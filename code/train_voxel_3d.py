"""
train_voxel_3d.py  -  the matched 3D voxel control, trained to mirror mf_train_nov3d.py
(agreed with the author 2026-12-18)

The question this answers
------------------------
Do the six depth maps actually buy anything over a plain full 3D voxel grid of the same protein,
in the same box, at the same resolution? To be worth printing, the answer has to come from a
comparison where the ONLY thing that differs is the representation.

So everything that can be shared with the 2D runs is imported from mf_train_nov3d.py rather
than written again here: the label reader, the label matrix, the "has a label" test, the
protein-centric Fmax, and the 95 % test-chain list. If that file changes, this one follows.
Identical by construction: splits, labels, number of output terms, Fmax, Adam at 1e-3, no
learning-rate schedule, best-valid-Fmax checkpoint selection, patience 15, max 50 epochs.

What differs, and why
---------------------
  * Input: one 192x192x192 binary occupancy grid (data/voxels_192) instead of six 192x192
    depth maps. One channel, no hydrophobicity - the author asked for the plain occupancy control.
  * Network: ONE 3D ResNet-18 instead of three 2D ResNet-18s. Same recipe otherwise: 7x7x7
    stem stride 2 + max pool, 2 blocks a stage, widths 64-128-256-512, global average pool,
    dropout 0.5, sigmoid head. 33.4 M weights against the 2D model's 33.5 M, so the comparison
    is not a size comparison.
  * Batch: only about 10 grids fit in 16 GB, so the batch of 32 is reached by gradient
    accumulation - 4 micro-batches of 8, one weight update. See the note on batch
    normalisation below, which is the one difference that cannot be waved away.

Batch normalisation under gradient accumulation (read this before trusting a result)
-----------------------------------------------------------------------------------
Accumulating 4 micro-batches of 8 gives the same GRADIENT as a batch of 32, but not the same
batch normalisation. Batch norm standardises each channel using the mean and variance of the
examples in front of it, so with micro-batches of 8 it sees 8 proteins, never 32. The 2D runs
normalised over 32. That is a real difference in the one place it is hard to argue is harmless.

Two honest ways out, both kept in this file. Pick with --norm:

  --norm batch   (default)  Batch normalisation, as in the 2D model. Then --micro must be
                            matched on the 2D side too: run the 2D model at micro-batch 8 with
                            4-step accumulation as well, so both normalise over 8 and both
                            update on 32. Nothing about either architecture changes. This is
                            the recommended route.
  --norm group              Group normalisation (32 groups) in place of every batch norm. It
                            uses no batch statistics at all, so accumulation becomes exactly a
                            batch of 32. If this is used it MUST be used on the 2D side too
                            (mf_train_nov3d.py --norm group): the layer comes from the shared
                            code/norm_layers.py so both models get the identical one.

Never run one representation with one choice and the other with the other.

Recorded for the paper, every epoch, in training_log.csv
--------------------------------------------------------
  epoch, train_loss, valid_loss, valid_fmax, best_cutoff, minutes,
  gpu_peak_MB      peak GPU memory that epoch (TF's own counter)
  spill            1 if the peak went over SPILL_WARN_MB, where this machine starts quietly
                   using ordinary system RAM and runs about 4x slower instead of failing
  sec_per_step     median seconds a micro-batch step took, so a spill shows up as a jump
  load_sec         seconds spent reading and unpacking grids that epoch (preprocessing cost)

Use. Nothing here opens a window.
----------------------------------------------------
  Step 1, data and labels, no GPU, saves nothing:
    python "code/train_voxel_3d.py" --cc1 --check
  Step 2, build the model, one real accumulated step, report memory and time, saves nothing:
    python "code/train_voxel_3d.py" --cc1 --model
  Step 3, rehearsal, 2 epochs on a slice, results mean nothing:
    python "code/train_voxel_3d.py" --cc1 --quick --seed 1
  Step 4, one real seed (hours - do not start without agreeing the GPU time first):
    python "code/train_voxel_3d.py" --cc1 --train --seed 1
  Molecular function is the default task; --cc1 switches to cell location, as in the 2D file.

--seed is required for --train and fixes everything that is random: weight initialisation,
dropout, and the order chains are shuffled in. Results go to a folder ending _seedN, so five
seeds sit side by side and can be averaged. Without a seed --train refuses to start, because
an unseeded run cannot be replicated and that is the whole point of this experiment.
"""
import sys, os, time, json
os.environ.setdefault("MPLBACKEND", "Agg")     # never open a window
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Everything shared with the 2D runs comes from the 2D file, so the two cannot drift apart.
import mf_train_nov3d as two_d
from mf_train_nov3d import (read_mf_labels, label_matrix, labelled, fmax, test_95_chains,
                            TASK_NAME, pos_weights, weighted_bce)
from norm_layers import make_norm
from accum import make_accum_step
from gpu_watch import spill_line_mb
import runstatus
import stopping
from warmup import LinearWarmup

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
VOXELS = ROOT / "data" / "voxels_192"
N = 192
PACKED_BYTES = N * N * N // 8

# ---- settings mirrored from mf_train_nov3d.py; do not change one without the other ----
WIDTHS = (64, 128, 256, 512)
BLOCKS = (2, 2, 2, 2)
DROPOUT = 0.5
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 15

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

EFFECTIVE_BATCH = 32            # the 2D runs' batch; reached here by accumulation
MICRO = 8                       # grids on the GPU at once
ACCUM = EFFECTIVE_BATCH // MICRO
GROUP = 20                      # chunks read together and shuffled, as in the 2D file
VALID_BATCH = 8                 # forward-only, so this only has to fit, not train
NORM = "batch"                  # --norm group swaps every batch norm for group norm
NORM_GROUPS = 32
AMP = False                     # --amp: mixed precision (float16 maths, float32 weights and
                                # output). About 1.6x faster and 1.8x less GPU memory on this
                                # card. It changes the arithmetic, so like --norm it must be
                                # used in BOTH models or neither.
SPILL_WARN_MB = 9000            # replaced at run time by gpu_watch.spill_line_mb(), which
                                # sets it from the memory actually free on the card

TASK = "mf"
N_TERMS = 489
LABELLED_ONLY = False
WEIGHTED = False
SEED = None
RESULTS = ROOT / "results" / "voxel3d_mf"

RUNS = {
    "mf": {"task": "mf", "folder": "voxel3d_mf",
           "what": "3D voxel control for molecular function, against mf_nov3d_run1"},
    "cc1": {"task": "cc", "folder": "voxel3d_cc", "labelled_only": True,
            "what": "3D voxel control for cell location, against cc_nov3d_run1"},
}


def select_run(name):
    global TASK, N_TERMS, LABELLED_ONLY, RESULTS
    c = RUNS[name]
    TASK = c["task"]
    two_d.TASK = TASK                       # the imported label reader follows this
    N_TERMS = len(read_mf_labels(TASK)[0])
    LABELLED_ONLY = c.get("labelled_only", False) and ("--keepall" not in sys.argv[1:])
    two_d.LABELLED_ONLY = LABELLED_ONLY
    RESULTS = ROOT / "results" / c["folder"]
    print(f"{name}: {c['what']}")
    print(f"Task: {TASK_NAME[TASK]} ({TASK.upper()}), {N_TERMS} terms -> {N_TERMS} outputs."
          + ("  Only chains that carry a label are used."
             if LABELLED_ONLY else "  All chains are used (unlabelled ones as all-no)."))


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
    """results/<folder>[_group][_amp][_microN]_seedN - one folder per seed, so five seeds sit
    side by side and nothing already measured is ever overwritten."""
    bits = [RESULTS.name]
    if NORM != "batch":
        bits.append(NORM)
    if AMP:
        bits.append("amp")
    if MICRO != 8:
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


def set_precision():
    """Mixed precision, if asked for. Called before the model is built, as Keras requires."""
    from tensorflow import keras
    if AMP:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision ON: float16 maths, float32 weights, float32 output. "
              "This changes the arithmetic - the 2D model must use --amp too.")


def set_seeds(seed):
    """Fixes weight initialisation, dropout and shuffling. Called before the model is built."""
    import random
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Seed {seed} set for python, numpy and tensorflow (weights, dropout and shuffling).")


# ---------------------------------------------------------------- reading the grids
def read_index():
    idx = pd.read_csv(VOXELS / "index.csv")
    return idx[idx.status == "ok"].reset_index(drop=True)


def load_grids(rows):
    """The occupancy grids for these rows, in row order. (n, 192, 192, 192, 1) float32.
    Stored bit-packed, so this unpacks; that cost is timed and logged as load_sec."""
    out = np.empty((len(rows), N, N, N, 1), np.float32)
    pos = np.arange(len(rows))
    for cf, g in rows.assign(_i=pos).groupby("chunk_file"):
        arr = np.load(VOXELS / "chunks" / cf)["voxels"]
        for i, p in zip(g._i.values, g.position.astype(int).values):
            out[i, ..., 0] = np.unpackbits(arr[p]).reshape(N, N, N)
    return out


def load_packed(rows):
    """The same grids still bit-packed, (n, 884736) uint8 - 0.9 MB a chain instead of 28 MB,
    so a whole validation split fits in memory. Unpack a slice at a time when predicting."""
    out = np.empty((len(rows), PACKED_BYTES), np.uint8)
    pos = np.arange(len(rows))
    for cf, g in rows.assign(_i=pos).groupby("chunk_file"):
        arr = np.load(VOXELS / "chunks" / cf)["voxels"]
        out[g._i.values] = arr[g.position.astype(int).values]
    return out


def unpack_batch(packed):
    """(b, 884736) uint8 -> (b, 192, 192, 192, 1) float32, the network's input."""
    b = len(packed)
    x = np.unpackbits(packed, axis=1).reshape(b, N, N, N, 1)
    return x.astype(np.float32)


# ---------------------------------------------------------------- step 1: check
def check():
    idx = read_index()
    terms, chain_terms = read_mf_labels(TASK)
    print(f"{TASK_NAME[TASK]} ({TASK.upper()}) terms: {len(terms)}")
    print(f"Chains with a grid: {len(idx):,}")

    # the control is only matched if it holds exactly the chains the depth maps hold
    di = pd.read_csv(ROOT / "data" / "depth_maps_192" / "index.csv")
    di = di[di.status == "ok"].reset_index(drop=True)
    same = len(di) == len(idx) and (di.chain.values == idx.chain.values).all()
    print(f"Same chains in the same order as data/depth_maps_192: {same}"
          + ("" if same else "  <-- STOP, the comparison is not matched"))

    print()
    print(f"{'split':6} {'chains':>7} {'no label':>12} {'labels/chain':>13}")
    for s in ["train", "valid", "test"]:
        d = idx[idx.split == s]
        Y = label_matrix(d.chain.values, terms, chain_terms)
        print(f"{s:6} {len(d):7,} {int((Y.sum(1) == 0).sum()):12,} {Y.sum(1).mean():13.2f}")
    if LABELLED_ONLY:
        for s in ["train", "valid"]:
            d = idx[idx.split == s]
            print(f"  {s} chains that carry a {TASK.upper()} label: "
                  f"{int(labelled(d.chain.values, chain_terms).sum()):,} of {len(d):,}")

    row = idx.iloc[0]
    t = time.time()
    arr = np.load(VOXELS / "chunks" / row.chunk_file)["voxels"]
    g = np.unpackbits(arr[int(row.position)]).reshape(N, N, N)
    print(f"\nOne chunk {row.chunk_file}: {arr.shape} {arr.dtype} packed")
    print(f"Chain {row.chain}: grid {g.shape}, {int(g.sum()):,} filled voxels "
          f"({g.mean() * 100:.3f} % of the box), read + unpacked in {time.time() - t:.2f} s")
    gb = sum(p.stat().st_size for p in (VOXELS / "chunks").glob("*.npz")) / 1e9
    print(f"Input storage on disk: {gb:.2f} GB for {len(idx):,} chains "
          f"({gb * 1e9 / len(idx) / 1024:.1f} KB a chain)")

    t = time.time()
    sample = idx.iloc[:MICRO]
    X = load_grids(sample)
    print(f"One micro-batch of {MICRO}: {X.shape} {X.dtype}, {X.nbytes / 1e6:.0f} MB in memory, "
          f"read in {time.time() - t:.2f} s ({(time.time() - t) / MICRO * 1000:.0f} ms a chain)")


# ---------------------------------------------------------------- step 2: the model
def res_block_3d(x, filters, stride, norm):
    """The 3D twin of mf_train_nov3d.res_block: conv - norm - relu - conv - norm, + shortcut, relu."""
    from tensorflow.keras import layers
    s = x
    x = layers.Conv3D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = norm()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv3D(filters, 3, padding="same", use_bias=False)(x)
    x = norm()(x)
    if stride != 1 or s.shape[-1] != filters:
        s = layers.Conv3D(filters, 1, strides=stride, use_bias=False)(s)
        s = norm()(s)
    return layers.Activation("relu")(layers.Add()([x, s]))


def build_model():
    from tensorflow.keras import layers, Model
    norm = make_norm(NORM, groups=NORM_GROUPS)
    inp = layers.Input((N, N, N, 1), name="voxels")
    x = layers.Conv3D(WIDTHS[0], 7, strides=2, padding="same", use_bias=False, name="stem")(inp)
    x = norm()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling3D(3, strides=2, padding="same")(x)
    for i, (w, nb) in enumerate(zip(WIDTHS, BLOCKS)):
        for b in range(nb):
            x = res_block_3d(x, w, 2 if (b == 0 and i > 0) else 1, norm)
    h = layers.GlobalAveragePooling3D(name="features")(x)
    h = layers.Dropout(DROPOUT)(h)
    out = layers.Dense(N_TERMS, activation="sigmoid", dtype="float32", name="scores")(h)
    return Model(inp, out, name="resnet18_3d_voxel")


def model_check():
    """Build the model, run one real accumulated update on real grids, report memory and time.
    Saves nothing."""
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    set_precision()
    if SEED is not None:
        set_seeds(SEED)
    m = build_model()
    print(f"Normalisation: {NORM}" + (f" ({NORM_GROUPS} groups)" if NORM == "group" else ""))
    print(f"Trainable numbers (weights): {m.count_params():,}")
    print(f"  the 2D model for comparison: ", end="")
    two_d.N_TERMS = N_TERMS
    print(f"{two_d.build_model().count_params():,}")

    idx = read_index()
    terms, chain_terms = read_mf_labels(TASK)
    rows = idx[idx.split == "train"].iloc[:EFFECTIVE_BATCH]
    t = time.time()
    X = load_grids(rows)
    load = time.time() - t
    Y = label_matrix(rows.chain.values, terms, chain_terms)
    print(f"Real batch: {X.shape} grids ({X.nbytes / 1e9:.2f} GB in RAM), {Y.shape} labels, "
          f"read in {load:.1f} s ({load / len(rows) * 1000:.0f} ms a chain)")

    opt = tf.keras.optimizers.Adam(LR)
    step = make_accum_step(m, opt, tf.keras.losses.binary_crossentropy, ACCUM)
    t = time.time()
    for k in range(ACCUM):
        s = slice(k * MICRO, (k + 1) * MICRO)
        loss = step(tf.constant(X[s]), tf.constant(Y[s]), k == 0, k == ACCUM - 1)
    print(f"First accumulated update ({ACCUM} x {MICRO} = {EFFECTIVE_BATCH}): loss {float(loss):.3f}, "
          f"{time.time() - t:.1f} s (the first is slow, it sets the GPU up)")
    tf.config.experimental.reset_memory_stats("GPU:0")
    ts = []
    for _ in range(3):
        t = time.time()
        for k in range(ACCUM):
            s = slice(k * MICRO, (k + 1) * MICRO)
            loss = step(tf.constant(X[s]), tf.constant(Y[s]), k == 0, k == ACCUM - 1)
        ts.append(time.time() - t)
    dt = float(np.median(ts))
    mem = tf.config.experimental.get_memory_info("GPU:0")
    print(f"Steady update: loss {float(loss):.3f}, {dt:.2f} s for {EFFECTIVE_BATCH} grids "
          f"({dt / EFFECTIVE_BATCH * 1000:.0f} ms a grid)")
    print(f"GPU memory peak: {mem['peak'] / 1e6:,.0f} MB"
          + ("   <-- OVER the spill line, it is using system RAM and running slow"
             if mem["peak"] / 1e6 > SPILL_WARN_MB else f"   (spill line {SPILL_WARN_MB:,} MB, clear)"))

    n_train = len(idx[idx.split == "train"])
    if LABELLED_ONLY:
        n_train = int(labelled(idx.chain[idx.split == "train"].values, chain_terms).sum())
    mins = n_train * dt / EFFECTIVE_BATCH / 60
    print(f"Time for one epoch over {n_train:,} training chains: about {mins:.0f} min "
          f"(GPU only; reading adds {n_train * load / len(rows) / 60:.0f} min unless it is "
          f"hidden behind the GPU by the prefetch thread)")
    print(f"50 epochs: about {mins * 50 / 60:.1f} h a seed. Five seeds: about {mins * 50 * 5 / 60 / 24:.1f} days.")


# ---------------------------------------------------------------- step 3: training
def train_batches(rows, Y, rng):
    """Micro-batches for one epoch, in the same shape as the 2D file's train_batches: chunks in
    random order, GROUP at a time, the group's chains shuffled together. Yields
    (x, y, first, last) so the caller knows where an accumulation window starts and ends."""
    chunks = rows.chunk_file.unique().copy()
    rng.shuffle(chunks)
    k = 0
    for g in range(0, len(chunks), GROUP):
        sel = np.where(rows.chunk_file.isin(chunks[g:g + GROUP]).values)[0]
        packed = load_packed(rows.iloc[sel])
        order = rng.permutation(len(sel))
        for s in range(0, len(order), MICRO):
            o = order[s:s + MICRO]
            yield unpack_batch(packed[o]), Y[sel[o]], k % ACCUM == 0, k % ACCUM == ACCUM - 1
            k += 1


def predict(model, packed):
    """Scores for chains held bit-packed, unpacked VALID_BATCH at a time so memory stays flat."""
    out = []
    for s in range(0, len(packed), VALID_BATCH):
        out.append(model.predict_on_batch(unpack_batch(packed[s:s + VALID_BATCH])))
    return np.concatenate(out)


def train(quick=False):
    import tensorflow as tf
    if SEED is None and not quick:
        raise SystemExit("--train needs --seed N. An unseeded run cannot be replicated, and "
                         "replication is the point of this experiment.")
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
    terms, chain_terms = read_mf_labels(TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    va = idx[idx.split == "valid"].reset_index(drop=True)
    if LABELLED_ONLY:
        n0 = len(tr), len(va)
        tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
        va = va[labelled(va.chain.values, chain_terms)].reset_index(drop=True)
        print(f"Using only chains with a {TASK.upper()} label: train {len(tr):,} of {n0[0]:,}, "
              f"valid {len(va):,} of {n0[1]:,}.")
    if len(tr) < 1000:
        raise SystemExit(f"Only {len(tr)} training chains have a label - something is wrong with "
                         f"the labels; stopping before the GPU is touched.")
    max_epochs, patience = MAX_EPOCHS, PATIENCE
    if quick:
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
    print(f"Train {len(tr):,} chains, valid {len(va):,} (valid Fmax uses the "
          f"{int((Yva.sum(1) > 0).sum()):,} with labels). {ACCUM} x {MICRO} = {EFFECTIVE_BATCH} "
          f"effective batch, {NORM} normalisation, up to {max_epochs} epochs, stop after "
          f"{patience} without a better valid Fmax." + ("   QUICK TEST" if quick else ""))

    # A fixed slice of the training chains, scored in inference mode each epoch. The author asked for
    # training Fmax next to validation Fmax; measuring it on every training chain would add a
    # third of an epoch, so a fixed sample the size of the validation set is used instead. The
    # same chains every epoch, so the number is comparable across epochs and runs.
    tr_sample = tr.iloc[:len(va)].reset_index(drop=True)
    Ytr_sample = label_matrix(tr_sample.chain.values, terms, chain_terms)

    t0 = time.time()
    Pva_packed = load_packed(va)
    Ptr_packed = load_packed(tr_sample)
    print(f"Valid grids loaded bit-packed: {Pva_packed.nbytes / 1e9:.2f} GB in memory, "
          f"{time.time() - t0:.0f} s")

    loss_fn = (weighted_bce(pos_weights(Ytr)) if WEIGHTED
               else tf.keras.losses.binary_crossentropy)
    model = build_model()
    opt = tf.keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    if AMP:
        # Mixed precision needs loss scaling or small float16 gradients vanish. Keras adds this
        # automatically only through model.compile(); this is a hand-written loop, so it is added
        # here. The pilot of 2026-12-18 ran WITHOUT it - see results/voxel3d_cc_group_amp_seed1.
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(model, opt, loss_fn, ACCUM)
    ckpt = tf.train.Checkpoint(model=model, optimizer=opt)
    manager = tf.train.CheckpointManager(ckpt, str(out / "last_epoch"), max_to_keep=1)
    log_file = out / "training_log.csv"
    log = pd.read_csv(log_file).to_dict("records") if log_file.exists() else []
    if log and manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        print(f"Continuing after epoch {len(log)} "
              f"(best valid Fmax so far {max(r['valid_fmax'] for r in log):.4f})")
    (out / "settings.json").write_text(json.dumps(
        {"seed": SEED, "norm": NORM, "norm_groups": NORM_GROUPS, "amp": AMP, "micro": MICRO, "accum": ACCUM,
         "effective_batch": EFFECTIVE_BATCH, "lr": LR, "warmup_updates": WARMUP, "train_n": TRAIN_N, "max_epochs": max_epochs,
         "patience": patience, "task": TASK, "n_terms": N_TERMS, "labelled_only": LABELLED_ONLY,
         "weights": int(model.count_params()), "voxels": str(VOXELS)}, indent=1))

    runstatus.write(out, script="train_voxel_3d.py", model="3d", stage="starting",
                    epoch=len(log), total_epochs=max_epochs, seed=SEED, lr=LR, norm=NORM,
                    amp=AMP, micro=MICRO, accum=ACCUM, task=TASK, message="model built, beginning",
                    level="info")

    best = max((r["valid_fmax"] for r in log), default=-1.0)
    since_best = (len(log) - 1 - max(range(len(log)), key=lambda i: log[i]["valid_fmax"])) if log else 0
    for epoch in range(len(log) + 1, max_epochs + 1):
        stop_now, stop_why, stop_info = stopping.verdict(
            log, FLOOR, patience=patience, max_epochs=max_epochs)
        if stop_now:
            print(f"  stopping: {stop_why}")
            runstatus.note(run_folder(), f"stopping: {stop_why}",
                           level="info", **stop_info)
            break
        # shuffling is seeded per epoch, so a re-started run shuffles the same way it would have
        rng = np.random.default_rng((SEED if SEED is not None else 0) * 10_000 + epoch)
        tf.config.experimental.reset_memory_stats("GPU:0")
        t = time.time()
        losses, step_times, load_sec = [], [], 0.0
        tlast = time.time()
        for x, y, first, last in two_d.prefetch(train_batches(tr, Ytr, rng)):
            load_sec += time.time() - tlast
            ts = time.time()
            losses.append(float(step(tf.constant(x), tf.constant(y), first, last)))
            step_times.append(time.time() - ts)
            tlast = time.time()
        Pva = predict(model, Pva_packed)
        vloss = float(tf.reduce_mean(loss_fn(Yva, Pva)))
        f, cut = fmax(Yva, Pva)
        Ptr = predict(model, Ptr_packed)
        f_tr, _ = fmax(Ytr_sample, Ptr)
        diversity = float(Pva.std(0).mean())      # collapses towards 0 if the model ignores input
        mem = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e6
        improved = f > best
        if improved:
            best, since_best = f, 0
            model.save_weights(str(out / "best_model.h5"))
        else:
            since_best += 1
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
                    "valid_loss": round(vloss, 5), "valid_fmax": round(f, 5), "best_cutoff": cut,
                    "minutes": round((time.time() - t) / 60, 2),
                    "gpu_peak_MB": round(mem, 1), "spill": int(mem > SPILL_WARN_MB),
                    "sec_per_step": round(float(np.median(step_times)), 4),
                    "load_sec": round(load_sec, 1),
                    "train_fmax": round(f_tr, 5), "pred_diversity": round(diversity, 6),
                    "lr": round(live_lr(opt), 8)})
        _s, _w, _i = stopping.verdict(log, FLOOR, patience=patience, max_epochs=max_epochs)
        log[-1]["escaped_plateau"] = _i.get("escaped_plateau")
        log[-1]["fmax_trend"] = _i.get("fmax_trend_per_epoch")
        log[-1]["floor"] = _i.get("floor")
        pd.DataFrame(log).to_csv(log_file, index=False)
        manager.save()
        done = len(log)
        per = float(np.mean([r["minutes"] for r in log]))
        runstatus.write(out, script="train_voxel_3d.py", model="3d", stage="training",
                        epoch=epoch, total_epochs=max_epochs, seed=SEED, lr=LR, norm=NORM,
                        amp=AMP, micro=MICRO, accum=ACCUM, effective_batch=EFFECTIVE_BATCH,
                        task=TASK, train_chains=len(tr), valid_chains=len(va),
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
    print(f"\nDone. Best valid Fmax {best:.4f}. Weights: {out / 'best_model.h5'}. "
          f"Log: {log_file}. Total {(time.time() - t0) / 60:.0f} min this session.")


# ---------------------------------------------------------------- gathering seeds
def gather():
    """Mean and standard deviation of the best valid Fmax across every seed found, next to the
    individual numbers. Writes <results>/seed_summary.csv."""
    rows = []
    for d in sorted(RESULTS.parent.glob(RESULTS.name + "*")):
        log = d / "training_log.csv"
        if not log.exists():
            continue
        t = pd.read_csv(log)
        s = json.loads((d / "settings.json").read_text()) if (d / "settings.json").exists() else {}
        best = t.loc[t.valid_fmax.idxmax()]
        rows.append({"run": d.name, "seed": s.get("seed"), "norm": s.get("norm"),
                     "epochs": len(t), "best_epoch": int(best.epoch),
                     "valid_fmax": float(best.valid_fmax),
                     "min_per_epoch": round(float(t.minutes.mean()), 2),
                     "gpu_peak_MB": float(t.gpu_peak_MB.max()) if "gpu_peak_MB" in t else None,
                     "spilled_epochs": int(t.spill.sum()) if "spill" in t else None})
    if not rows:
        print(f"No runs found under {RESULTS.parent / RESULTS.name}*"); return
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    f = df.valid_fmax.values
    print(f"\n{len(f)} seeds: valid Fmax mean {f.mean():.4f}, standard deviation {f.std(ddof=1):.4f} "
          f"(range {f.min():.4f} to {f.max():.4f})" if len(f) > 1 else
          f"\nOnly one seed so far: valid Fmax {f[0]:.4f}")
    out = RESULTS.parent / f"{RESULTS.name}_seed_summary.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--norm" in args:
        NORM = args[args.index("--norm") + 1]
        if NORM not in ("batch", "group"):
            raise SystemExit("--norm takes 'batch' or 'group'")
    if "--micro" in args:
        MICRO = int(args[args.index("--micro") + 1])
        ACCUM = max(1, EFFECTIVE_BATCH // MICRO)
    if "--amp" in args:
        AMP = True
    if "--seed" in args:
        SEED = int(args[args.index("--seed") + 1])
    select_run("cc1" if "--cc1" in args else "mf")
    if "--check" in args:
        check()
    elif "--model" in args:
        model_check()
    elif "--quick" in args:
        train(quick=True)
    elif "--train" in args:
        train()
    elif "--gather" in args:
        gather()
    else:
        print(__doc__)
