"""
mf_train_projection.py  -  GO molecular-function training on the author's projection matrices (0.3 A)

What this is
  The same task, splits and scoring as the four Nov3D depth-map runs, so the result can be put
  straight next to them, but on the projection matrices built by build_projection_03.py
  (data/projection_0.3A): three matrices per chain, XY, XZ and YZ, 0.3 A pixels, each pixel
  holding the mean signed perpendicular distance of the atoms that land in it, empty pixels NaN.
  The number to beat is run 1's validation Fmax of 0.3259.

The design (agreed with the author, 15-16 Dec). It is fixed.
  - 489 GO molecular-function terms -> 489 sigmoid outputs, binary cross-entropy, Fmax scoring,
    the same train / valid chains as mf_train_nov3d.py (29,898 / 3,322).
  - Three branches, one per matrix. They cannot be stacked as channels, because XY, XZ and YZ
    have different shapes. Each branch is convolutional all the way through and ends in global
    average pooling, so it accepts any input size. The three are then joined.
  - Two channels per matrix:
      channel 0 = the signed distance, scaled (see DIST_SCALE), 0 where the pixel is empty
      channel 1 = the mask: 1 where an atom landed, 0 where the pixel is empty
    The author's decision: without the mask an empty pixel would read as an atom sitting exactly on
    the plane, which is a real and common position.
  - The protein's real size is given to the network as four extra numbers, because global pooling
    throws absolute size away (same idea as --run4 of mf_train_nov3d.py, which fed ray spacing in):
    the three extents x, y, z in A and the atom count, each as log10 and centred (see size_features).
  - Dropout before the last layer and weight decay throughout, in from the first run. Across all
    four depth-map runs the real obstacle was the network memorising the 29,898 training chains,
    and neither was ever tried.
  - Batches are built from chains of similar matrix size, so little padding is needed, and the
    batch size shrinks for big chains so the GPU never runs out: the biggest XY matrix is about
    1.08 million pixels against a median of 32,000, and the biggest chains run one at a time.
  - Anything bigger than MAX_PIXELS is coarsened first (2x2 or 3x3 pixels averaged into one), which
    touches well under 1% of chains and keeps the biggest ones from blowing up GPU memory.
  - Results in results/mf_projection_run1. Patience 15, up to 50 epochs, resumable.
  - The GO test set is NOT scored. It has been used once (depth-map run 1) and every further use
    weakens it. --test refuses unless --force is also given.

Two faults found in the first rehearsal (16 Dec, both fixed here)
  - The labels were joined on the wrong name. The matrices are keyed by the file name, e.g.
    11AS-A_0, but the GO label file calls that chain 11AS-A. Every chain came out with no label.
    read_index() now adds a pdb_chain column with the trailing _0 removed, labels_for() joins on
    it, and check_label_coverage() stops the run if under half the training chains have a label,
    so this cannot pass unnoticed again.
  - AdamW crashed with "libdevice not found at ./libdevice.10.bc": its compiled (XLA) update path
    wants a CUDA file this installation cannot find. The optimiser is now built with that path
    switched off, and setup() proves one learning step runs before training starts, falling back
    to Adam + L2 penalties if AdamW still refuses.

Jupyter. RESTART THE KERNEL FIRST if this file was saved after the kernel
started, otherwise the import fails with ModuleNotFoundError even though the file is there.
  Step 1, rehearsal (a few minutes, results mean nothing, nothing is kept):
    %run "code/mf_train_projection.py" --quick
  Step 2, the real training (hours; safe to stop and re-run, it continues where it left off):
    %run "code/mf_train_projection.py" --train
  Optional checks (cheap):
    %run "code/mf_train_projection.py" --check    (data and labels, no GPU)
    %run "code/mf_train_projection.py" --model    (build it, one learning step)

Cell-location run (added 2026-12-16): add --cc to any of the above. The matrices, the network and
the splits stay exactly the same; only the labels change, from the 489 function terms to the 320
cell-location terms (GO cellular component: nucleus, mitochondrion, membrane, and so on), and with
them the width of the last layer. Results go to results/cc_projection_run1, so the function run is
untouched. Only chains that carry a cell-location label are used (11,300 train / 1,298 valid of
29,898 / 3,322): here an unlabelled chain means nobody wrote the location down, not that the protein
is nowhere, and for this question that is most of the set. Add --keepall to keep them all as all-no.
    %run "code/mf_train_projection.py" --cc --check
    %run "code/mf_train_projection.py" --cc --quick
    %run "code/mf_train_projection.py" --cc --train

Third channel, hydrophobicity (added 2026-12-17): add --hydro to any of the above, on its own or
with --cc. The matrices keep channel 0 (signed distance) and channel 1 (the mask) exactly as they
are and gain channel 2: the mean Kyte-Doolittle hydrophobicity of the atoms in that pixel, built by
build_projection_hydro_03.py into data/projection_0.3A_hydro on the very same grid, divided by 4.5
so it runs -1 to +1. Nothing else changes: same grid, same network (except the first convolution,
which now reads three numbers per pixel instead of two), same splits, same labels, same scoring.
Without --hydro the two-channel runs behave exactly as before. Results go to
results/mf_projection_hydro_run1 and results/cc_projection_hydro_run1, so no earlier run is
overwritten. Numbers to beat: MF 0.2646, CC 0.2746 (the same network on two channels).
    %run "code/mf_train_projection.py" --hydro --check
    %run "code/mf_train_projection.py" --hydro --quick
    %run "code/mf_train_projection.py" --hydro --train
    %run "code/mf_train_projection.py" --cc --hydro --train
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

# make sure Python looks in the code folder, and forget any stale listing of it (Jupyter caches it)
import importlib
for _d in (str(Path(__file__).resolve().parent)):
    if _d not in sys.path:
        sys.path.insert(0, _d)
importlib.invalidate_caches()


def _point_xla_at_cuda():
    """If the CUDA file libdevice.10.bc is somewhere in this conda environment, tell TensorFlow
    where it is. Harmless when it is not found, and must happen before TensorFlow is imported.
    This is the file whose absence crashed the first rehearsal ("libdevice not found")."""
    if "XLA_FLAGS" in os.environ:
        return None
    for sub in ("Library/nvvm/libdevice", "nvvm/libdevice"):
        f = Path(sys.prefix) / sub / "libdevice.10.bc"
        if f.exists():
            root = f.parent.parent.parent                  # the folder that holds nvvm/
            os.environ["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={root}"
            return str(root)
    return None


_XLA_DIR = _point_xla_at_cuda()

# reuse the label reading, the Fmax scoring and the test-set list from the depth-map script,
# so the two studies cannot drift apart
from mf_train_nov3d import read_mf_labels, label_matrix, fmax, test_95_chains, TASK_NAME

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
DATA = ROOT / "data" / "projection_0.3A"
CHUNKS = DATA / "chunks"
HYDRO_DATA = ROOT / "data" / "projection_0.3A_hydro"       # the companion hydrophobicity folder
HYDRO_CHUNKS = HYDRO_DATA / "chunks"
RESULTS = ROOT / "results" / "mf_projection_run1"
PLANES = ["XY", "XZ", "YZ"]
PIXEL = 0.3                  # A per pixel in the saved matrices
N_TERMS = 489

# ---- which question is being asked -------------------------------------------------------------
# "mf" = what the protein does (molecular function, 489 terms), the first projection run.
# "cc" = where in the cell it lives (cellular component, 320 terms), added 2026-12-16 with --cc.
# Only the labels and the width of the last layer change; the matrices and the network are the same.
TASK = "mf"
MIN_LABEL_SHARE = 0.5        # the guard: under this share of labelled training chains, stop
LABELLED_ONLY = False        # CC: use only chains that carry a cell-location label

# ---- how many channels each matrix carries -----------------------------------------------------
# 2 (default, unchanged): channel 0 signed distance, channel 1 mask.
# 3 (--hydro, added 17 Dec): channel 2 = mean Kyte-Doolittle hydrophobicity of the atoms in the
# pixel, read from data/projection_0.3A_hydro, built by build_projection_hydro_03.py on exactly
# the same grid. Everything else - grid, network, splits, labels, scoring - stays the same, so the
# only difference between a 2-channel and a 3-channel run is the extra channel.
HYDRO = False
CHANNELS = 2


def read_labels():
    """(list of term ids, dict chain -> term ids) for the current task."""
    return read_mf_labels(TASK)


def select_cc(keepall=False):
    """Switch to the cell-location question. Call before anything else."""
    global TASK, N_TERMS, RESULTS, MIN_LABEL_SHARE, LABELLED_ONLY
    TASK = "cc"
    N_TERMS = len(read_mf_labels("cc")[0])
    RESULTS = ROOT / "results" / "cc_projection_run1"
    LABELLED_ONLY = not keepall
    # Only about 38% of training chains carry a cell-location label (11,300 of 29,898), far fewer
    # than the 83.5% with a function label, so the "join has failed" guard has to allow for that.
    MIN_LABEL_SHARE = 0.25
    # --hydro, applied next, renames the results folder, so don't name it twice
    where = "" if "--hydro" in sys.argv[1:] else f" Results in {RESULTS}."
    print(f"Task: {TASK_NAME['cc']} (CC), {N_TERMS} terms -> {N_TERMS} outputs.{where}"
          + ("  Only chains that carry a label are used." if LABELLED_ONLY
             else "  All chains are used (unlabelled ones as all-no)."))


def select_hydro():
    """Switch on the third channel, the hydrophobicity. Call AFTER select_cc, because it renames
    the results folder of whichever task is being run."""
    global HYDRO, CHANNELS, RESULTS
    if not (HYDRO_DATA / "index.csv").exists():
        raise SystemExit(
            f"STOP: no hydrophobicity data at {HYDRO_DATA}. Build it first with\n"
            f'  %run "code/build_projection_hydro_03.py" --all')
    HYDRO = True
    CHANNELS = 3
    RESULTS = ROOT / "results" / f"{TASK}_projection_hydro_run1"
    print(f"Third channel ON: mean Kyte-Doolittle hydrophobicity per pixel, divided by "
          f"{HYDRO_SCALE} so it runs -1 to +1, read from {HYDRO_DATA.name}. "
          f"Empty pixels and pixels whose residues have no table value are 0 in this channel, "
          f"as they are in the distance channel; the mask channel still says which pixels hold "
          f"atoms. Results in {RESULTS}.")

# ---- how the numbers are prepared -------------------------------------------------------------
DIST_SCALE = 30.0            # signed distances are divided by 30 A, so a typical pixel is about
                             # -1 to +1 and the network sees numbers of the same size as before
DIST_CLIP = 10.0             # only the few very long proteins reach this (|x| over 300 A)
HYDRO_SCALE = 4.5            # Kyte-Doolittle runs -4.5 (arginine) to +4.5 (isoleucine), so dividing
                             # by 4.5 puts the third channel in exactly -1 to +1, the same size of
                             # number as the distance channel. Nothing is clipped: it cannot overrun.
MAX_PIXELS = 400_000         # a matrix bigger than this is averaged down 2x2 (or 3x3) first
PAD_TO = 32                  # padded sizes are rounded up to a multiple of 32 (5 halvings in the net)

# ---- the network -------------------------------------------------------------------------------
WIDTHS = (64, 128, 256, 512)   # ResNet-18 widths, as in depth-map run 1
BLOCKS = (2, 2, 2, 2)
DROPOUT = 0.5                  # before the 489 outputs
WEIGHT_DECAY = 1e-4            # on every convolution and dense weight
SIZE_UNITS = 16                # the little layer the four size numbers go through

# ---- training ----------------------------------------------------------------------------------
MAX_BATCH = 32
PIXEL_BUDGET = 3_500_000       # pixels per batch (about 32 median chains); big chains get small
                               # batches automatically, the very biggest run one at a time
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 15
GROUP = 20                     # chunks read together (about 2,000 chains), sorted by size and batched


# ------------------------------------------------------------------ reading the data
def read_index():
    """The index of built matrices, plus a pdb_chain column that matches the label file.

    The matrices are keyed by the file name, e.g. 11AS-A_0, but the GO label file (and the
    depth-map index) calls that chain 11AS-A: the trailing _0 is only the file's position in
    the benchmark listing. Joining on the wrong one gives every chain zero labels."""
    idx = pd.read_csv(DATA / "index.csv")
    idx = idx[idx.status == "ok"].reset_index(drop=True)
    idx["pdb_chain"] = idx.chain.str.replace(r"_\d+$", "", regex=True)
    if HYDRO:                      # with the third channel on, a chain needs matrices in both folders
        idx = restrict_to_hydro(idx)
    return idx


def restrict_to_hydro(idx):
    """With the third channel on, keep only the chains that have hydrophobicity matrices too.

    Normally that is all of them, because the two builds read the same files and skip for the same
    reasons. If the hydrophobicity build is unfinished, this keeps the run honest by training on
    the chains that really have all three channels, and says how many were dropped - rather than
    crashing half way through an epoch."""
    h = pd.read_csv(HYDRO_DATA / "index.csv")
    h = h[h.status == "ok"]
    keep = idx.chain.isin(set(h.chain.values))
    if not keep.all():
        print(f"Third channel: {int((~keep).sum()):,} of {len(idx):,} chains have no "
              f"hydrophobicity matrices yet and are left out "
              f"({int(keep.sum()):,} remain). Finish build_projection_hydro_03.py --all to use all.")
    return idx[keep].reset_index(drop=True)


def labels_for(rows, terms, chain_terms):
    """The (n chains, 489) 0/1 label matrix for these index rows, joined on pdb_chain."""
    return label_matrix(rows.pdb_chain.values, terms, chain_terms)


def check_label_coverage(Y, what):
    """Stops the run if the join has clearly failed. About 83% of training chains carry at least
    one MF label (4,941 of 29,898 carry none), so anything under half means something is wrong.
    For the cell-location question the real share is about 38%, so MIN_LABEL_SHARE drops to 25%."""
    share = float((Y.sum(1) > 0).mean()) if len(Y) else 0.0
    if share < MIN_LABEL_SHARE:
        raise SystemExit(
            f"STOP: only {share:.1%} of the {len(Y):,} {what} chains have a {TASK.upper()} label "
            f"(expected at least {MIN_LABEL_SHARE:.0%}). The join to nrPDB-GO_annot.tsv has failed, "
            f"so training now would learn nothing but zeros. Nothing was run.")
    return share


def load_group(rows):
    """Reads the matrices of these chains. Returns {chain: (XY, XZ, YZ)} where each entry is the
    pair (distance matrix, hydrophobicity matrix or None), float32, NaN = empty.

    With HYDRO on, the hydrophobicity chunk of the same name is opened as well. The two folders
    were cut into chunks the same way by the same file listing, so chain C is in the same-named
    chunk in both; the shapes are compared below and a mismatch stops the run rather than being
    quietly padded over."""
    data = {}
    for cf, g in rows.groupby("chunk_file"):
        with np.load(CHUNKS / cf) as z:
            dist = {ch: tuple(z[f"{ch}__{p}"].astype(np.float32) for p in PLANES)
                    for ch in g.chain.values}
        if not HYDRO:
            for ch, d in dist.items():
                data[ch] = tuple((m, None) for m in d)
            continue
        hp = HYDRO_CHUNKS / cf
        if not hp.exists():
            raise SystemExit(f"STOP: {hp} is missing. The hydrophobicity build has not reached "
                             f"this chunk yet - finish build_projection_hydro_03.py --all first.")
        with np.load(hp) as z:
            for ch in g.chain.values:
                key = f"{ch}__%s_H"
                if key % "XY" not in z:
                    raise SystemExit(f"STOP: chain {ch} has no hydrophobicity matrices in {hp}.")
                hyd = tuple(z[key % p].astype(np.float32) for p in PLANES)
                for a, b, p in zip(dist[ch], hyd, PLANES):
                    if a.shape != b.shape:
                        raise SystemExit(
                            f"STOP: chain {ch} plane {p}: distance matrix {a.shape} but "
                            f"hydrophobicity matrix {b.shape}. The two folders do not line up.")
                data[ch] = tuple(zip(dist[ch], hyd))
    return data


def coarse_factor(shape):
    """How many pixels to average into one so the matrix fits under MAX_PIXELS. 1 = leave it alone."""
    px = shape[0] * shape[1]
    return 1 if px <= MAX_PIXELS else int(np.ceil(np.sqrt(px / MAX_PIXELS)))


def coarsen(m, k):
    """Averages k x k blocks of pixels into one, ignoring empty ones (a block of only empty
    pixels stays empty). Used on the few giant matrices."""
    if k <= 1:
        return m
    r, c = m.shape
    m = np.pad(m, ((0, (-r) % k), (0, (-c) % k)), constant_values=np.nan)
    b = m.reshape(m.shape[0] // k, k, m.shape[1] // k, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-empty blocks
        out = np.nanmean(b, axis=(1, 3))
    return out.astype(np.float32)


def plane_tensor(pairs):
    """A list of one plane's (distance, hydrophobicity) pairs -> one (n, rows, cols, CHANNELS)
    float32 array. The matrices have different shapes; shorter ones are padded at the bottom and
    right with empty pixels (every channel 0).
    Channel 0 = scaled signed distance (0 where empty)
    Channel 1 = the mask: 1 where an atom landed, 0 where the pixel is empty
    Channel 2 = scaled mean hydrophobicity (0 where empty, and 0 in the rare pixel whose residues
                have no table value), only when HYDRO is on.
    Both channels are coarsened by the same factor, so they stay on the same pixels."""
    ks = [coarse_factor(d.shape) for d, _ in pairs]
    ms = [coarsen(d, k) for (d, _), k in zip(pairs, ks)]
    hs = [None if h is None else coarsen(h, k) for (_, h), k in zip(pairs, ks)]
    R = int(np.ceil(max(m.shape[0] for m in ms) / PAD_TO) * PAD_TO)
    C = int(np.ceil(max(m.shape[1] for m in ms) / PAD_TO) * PAD_TO)
    x = np.zeros((len(ms), R, C, CHANNELS), np.float32)
    for i, m in enumerate(ms):
        ok = np.isfinite(m)
        r, c = m.shape
        x[i, :r, :c, 0] = np.where(ok, np.clip(m / DIST_SCALE, -DIST_CLIP, DIST_CLIP), 0.0)
        x[i, :r, :c, 1] = ok
        if CHANNELS > 2:
            h = hs[i]
            x[i, :r, :c, 2] = np.where(np.isfinite(h), h / HYDRO_SCALE, 0.0)
    return x


# the four size numbers: log10 of the x, y and z extents in A and of the atom count, each minus the
# log10 of the median chain's value and divided by 0.25, so they run about -1 to +1
SIZE_CENTRE = np.array([np.log10(57.6), np.log10(43.3), np.log10(37.5), np.log10(1850.0)], np.float32)


def size_features(rows):
    """(n, 4) float32. Extents come from the matrix dimensions: rows_XY = x, cols_XY = y, cols_XZ = z."""
    v = np.stack([rows.rows_XY.values * PIXEL, rows.cols_XY.values * PIXEL,
                  rows.cols_XZ.values * PIXEL, rows.n_atoms.values], 1).astype(np.float32)
    return ((np.log10(np.maximum(v, 1.0)) - SIZE_CENTRE) / 0.25).astype(np.float32)


def make_batch(data, rows):
    """rows = the index rows of one batch -> ([XY, XZ, YZ, sizes]) ready for the network."""
    xs = [plane_tensor([data[c][p] for c in rows.chain.values]) for p in range(3)]
    return xs + [size_features(rows)]


def batch_plan(rows):
    """Groups chains of similar matrix size together. Returns a list of index arrays.
    Chains are sorted by their total pixel count; a batch is filled until it would pass
    PIXEL_BUDGET pixels (counting the padding to the biggest chain in it) or MAX_BATCH chains.
    So median chains come 32 at a time and the biggest ones alone."""
    px = (rows.rows_XY.values * rows.cols_XY.values + rows.rows_XZ.values * rows.cols_XZ.values
          + rows.rows_YZ.values * rows.cols_YZ.values)
    px = np.minimum(px, 3 * MAX_PIXELS)              # giants are coarsened before they reach the GPU
    order = np.argsort(px)
    plan, cur, big = [], [], 0
    for i in order:
        new_big = max(big, px[i])
        if cur and ((len(cur) + 1) * new_big > PIXEL_BUDGET or len(cur) >= MAX_BATCH):
            plan.append(np.array(cur)); cur, big = [i], px[i]
        else:
            cur.append(i); big = new_big
    if cur:
        plan.append(np.array(cur))
    return plan


def epoch_batches(rows, Y, rng):
    """Yields (inputs, labels) for one epoch. Chunks are visited in random order, GROUP at a time;
    inside a group the chains are sorted by size into batches and the batches are shuffled."""
    chunks = rows.chunk_file.unique().copy()
    rng.shuffle(chunks)
    for g in range(0, len(chunks), GROUP):
        sel = np.where(rows.chunk_file.isin(chunks[g:g + GROUP]).values)[0]
        part = rows.iloc[sel]
        data = load_group(part)
        plan = batch_plan(part)
        for b in rng.permutation(len(plan)):
            take = plan[b]
            yield make_batch(data, part.iloc[take]), Y[sel[take]]


def prefetch(gen, size=4):
    """Reads the next batches from disk while the GPU is busy."""
    import threading, queue
    q = queue.Queue(size)

    def work():
        try:
            for item in gen:
                q.put(item)
        finally:
            q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


# ------------------------------------------------------------------ the model
def res_block(x, filters, stride, reg):
    from tensorflow.keras import layers
    s = x
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                      kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or s.shape[-1] != filters:
        s = layers.Conv2D(filters, 1, strides=stride, use_bias=False, kernel_regularizer=reg)(s)
        s = layers.BatchNormalization()(s)
    return layers.Activation("relu")(layers.Add()([x, s]))


def branch(inp, name, reg):
    """ResNet-18 on one matrix, ending in global average pooling so any input size works."""
    from tensorflow.keras import layers
    x = layers.Conv2D(WIDTHS[0], 7, strides=2, padding="same", use_bias=False,
                      kernel_regularizer=reg, name=f"{name}_stem")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    for i, (w, nb) in enumerate(zip(WIDTHS, BLOCKS)):
        for b in range(nb):
            x = res_block(x, w, 2 if (b == 0 and i > 0) else 1, reg)
    return layers.GlobalAveragePooling2D(name=f"{name}_features")(x)


def build_model(use_l2):
    """use_l2: True when the weight decay has to be done with L2 penalties (older TensorFlow,
    no AdamW). With AdamW the decay is in the optimiser instead and no penalty is added."""
    from tensorflow.keras import layers, Model, regularizers
    reg = regularizers.l2(WEIGHT_DECAY) if use_l2 else None
    ins = [layers.Input((None, None, CHANNELS), name=f"{p}_matrix") for p in PLANES]
    feats = [branch(i, f"resnet_{p}", reg) for i, p in zip(ins, PLANES)]
    size_in = layers.Input((4,), name="size")
    feats.append(layers.Dense(SIZE_UNITS, activation="relu", kernel_regularizer=reg,
                              name="size_features")(size_in))
    h = layers.Concatenate(name="merge")(feats)
    h = layers.Dropout(DROPOUT)(h)
    out = layers.Dense(N_TERMS, activation="sigmoid", kernel_regularizer=reg, name="mf_scores")(h)
    return Model(ins + [size_in], out,
                 name=f"three_branch_projection_{TASK}_{CHANNELS}ch")


def make_optimizer(route):
    """Builds one of two ways of doing weight decay.

    "adamw": AdamW, which subtracts the decay from the weights directly (decoupled decay, the
             textbook version). jit_compile=False because this machine's TensorFlow cannot find
             the CUDA file libdevice.10.bc that AdamW's compiled update path wants, and that is
             what crashed the first rehearsal with "libdevice not found at ./libdevice.10.bc".
             Switching the compiled path off uses the ordinary one instead; it is the same
             arithmetic, only not fused, and costs almost nothing here because the optimiser is a
             tiny part of the work next to the three ResNets.
    "l2":     the old reliable optimiser plus an L2 penalty of the same size on every weight.
              Not decoupled: with Adam the penalty is divided by each weight's own step size, so it
              is weaker on weights with big gradients. Same intent, not identical maths.
    Returns (optimizer, use_l2, one line saying what it is)."""
    import tensorflow as tf
    if route == "adamw":
        for holder in (tf.keras.optimizers, getattr(tf.keras.optimizers, "experimental", None)):
            if holder is not None and hasattr(holder, "AdamW"):
                try:
                    opt = holder.AdamW(learning_rate=LR, weight_decay=WEIGHT_DECAY, jit_compile=False)
                except TypeError:
                    opt = holder.AdamW(learning_rate=LR, weight_decay=WEIGHT_DECAY)
                return opt, False, (f"AdamW, learning rate {LR}, weight decay {WEIGHT_DECAY} "
                                    f"(decoupled, compiled update path off)")
        raise RuntimeError("this TensorFlow has no AdamW")
    legacy = getattr(tf.keras.optimizers, "legacy", None)
    opt = (legacy.Adam if legacy is not None and hasattr(legacy, "Adam") else tf.keras.optimizers.Adam)(LR)
    return opt, True, (f"Adam, learning rate {LR}, with L2 penalties of {WEIGHT_DECAY} on every "
                       f"weight (weight decay, but not decoupled)")


def setup(verbose=True):
    """Builds the network, the optimiser and the two compiled steps, and proves on a tiny made-up
    batch that one learning step actually runs on this machine. If AdamW fails (the libdevice
    crash, or anything else from the optimiser), it falls back to Adam + L2 penalties and says so,
    instead of dying in the middle of the first epoch. Everything the probe touched is thrown away
    and the model is rebuilt from scratch, so training starts from fresh weights.
    Returns (model, optimizer, train_step, predict_step, how it is set up)."""
    import tensorflow as tf
    dummy_x = [np.zeros((2, 64, 64, CHANNELS), np.float32) for _ in range(3)] + [np.zeros((2, 4), np.float32)]
    dummy_y = np.zeros((2, N_TERMS), np.float32)
    last = None
    for route in ("adamw", "l2"):
        try:
            opt, use_l2, how = make_optimizer(route)
            model = build_model(use_l2)
            train_step, predict_step = make_steps(model, opt, use_l2)
            train_step(*[tf.convert_to_tensor(a) for a in dummy_x], tf.convert_to_tensor(dummy_y))
        except Exception as e:                       # includes the libdevice InternalError
            last = e
            if verbose:
                print(f"Weight-decay route '{route}' does not work on this machine "
                      f"({type(e).__name__}: {str(e).splitlines()[0][:120]}). Trying the next one.")
            continue
        del model, opt, train_step, predict_step     # throw the probe away, start clean
        tf.keras.backend.clear_session()
        opt, use_l2, how = make_optimizer(route)
        model = build_model(use_l2)
        train_step, predict_step = make_steps(model, opt, use_l2)
        if verbose:
            print(f"Weight decay: {how}"
                  + (f"   (CUDA files found at {_XLA_DIR})" if _XLA_DIR else ""))
        return model, opt, train_step, predict_step, how
    raise SystemExit(f"Neither weight-decay route runs on this machine. Last error: {last}")


def make_steps(model, opt, use_l2):
    """One compiled training step and one prediction step, both written for any input size, so
    TensorFlow builds the graph once instead of rebuilding it for every new matrix shape."""
    import tensorflow as tf
    spec = [tf.TensorSpec([None, None, None, CHANNELS], tf.float32) for _ in range(3)] + \
           [tf.TensorSpec([None, 4], tf.float32)]

    @tf.function(input_signature=spec + [tf.TensorSpec([None, N_TERMS], tf.float32)])
    def train_step(x0, x1, x2, s, y):
        with tf.GradientTape() as tape:
            p = model([x0, x1, x2, s], training=True)
            loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y, p))
            total = loss + tf.add_n(model.losses) if (use_l2 and model.losses) else loss
        grads = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function(input_signature=spec)
    def predict_step(x0, x1, x2, s):
        return model([x0, x1, x2, s], training=False)

    return train_step, predict_step


def save_weights(model, path):
    """Saves the weights, falling back to the newer .weights.h5 name if this Keras insists on it."""
    try:
        model.save_weights(str(path))
        return path
    except Exception:
        p2 = path.with_name(path.name.replace(".h5", ".weights.h5"))
        model.save_weights(str(p2))
        return p2


def predict_all(predict_step, rows, Y=None):
    """Scores every chain in rows, in size-sorted batches. Returns scores in the order of rows."""
    import tensorflow as tf
    P = np.zeros((len(rows), N_TERMS), np.float32)
    chunks = rows.chunk_file.unique()
    for g in range(0, len(chunks), GROUP):
        sel = np.where(rows.chunk_file.isin(chunks[g:g + GROUP]).values)[0]
        part = rows.iloc[sel]
        data = load_group(part)
        for take in batch_plan(part):
            x = make_batch(data, part.iloc[take])
            P[sel[take]] = predict_step(*[tf.convert_to_tensor(a) for a in x]).numpy()
    return P


# ------------------------------------------------------------------ step 1: check the data
def check():
    idx = read_index()
    terms, chain_terms = read_labels()
    print(f"Chains with matrices: {len(idx):,}   {TASK_NAME[TASK]} ({TASK.upper()}) terms: {len(terms)}"
          f"   channels: {CHANNELS}")
    print(f"{'split':6} {'chains':>7} {'no label':>12} {'labels/chain':>13}")
    for s in ["train", "valid", "test"]:
        d = idx[idx.split == s]
        Y = labels_for(d, terms, chain_terms)
        print(f"{s:6} {len(d):7,} {int((Y.sum(1) == 0).sum()):12,} {Y.sum(1).mean():13.2f}")
    share = check_label_coverage(labels_for(idx[idx.split == "train"], terms, chain_terms), "training")
    print(f"Labels joined: {share:.1%} of training chains have at least one {TASK.upper()} term "
          f"(mf_train_nov3d.py gets the same share: 83.5% for MF, 37.8% for CC).")
    if LABELLED_ONLY:
        for s in ["train", "valid"]:
            d = idx[idx.split == s]
            n = int((labels_for(d, terms, chain_terms).sum(1) > 0).sum())
            print(f"  {s}: {n:,} of {len(d):,} chains will be used.")

    # What you get without looking at the protein at all.
    Ytr = labels_for(idx[idx.split == "train"], terms, chain_terms)
    Yva = labels_for(idx[idx.split == "valid"], terms, chain_terms)
    use = (Ytr.sum(1) > 0) if LABELLED_ONLY else slice(None)
    f_freq, c_freq = fmax(Yva, np.tile(Ytr[use].mean(0), (len(Yva), 1)))
    print(f"Valid Fmax without looking at the protein (each term at its training frequency): "
          f"{f_freq:.4f} at cut-off {c_freq:.2f}. Anything above that is real learning.")

    for p in PLANES:
        px = (idx[f"rows_{p}"] * idx[f"cols_{p}"]).values
        print(f"{p}: pixels per matrix median {int(np.median(px)):,}, "
              f"99th percentile {int(np.percentile(px, 99)):,}, largest {px.max():,}; "
              f"coarsened first: {(px > MAX_PIXELS).sum()} chains")

    rows = idx[idx.split == "train"].iloc[:8]
    data = load_group(rows)
    x = make_batch(data, rows)
    for p, a in zip(PLANES, x[:3]):
        line = (f"{p} batch of 8: {a.shape}, distance channel {a[..., 0].min():.2f} to "
                f"{a[..., 0].max():.2f}, filled pixels {a[..., 1].mean():.1%}")
        if CHANNELS > 2:
            m = a[..., 1] > 0                      # the pixels that actually hold atoms
            h = a[..., 2][m]
            line += (f", hydrophobicity channel {h.min():+.2f} to {h.max():+.2f}, mean over filled "
                     f"pixels {h.mean():+.3f} ({h.mean() * HYDRO_SCALE:+.2f} on the "
                     f"Kyte-Doolittle scale), zero in {float((h == 0).mean()):.2%} of them")
        print(line)
    print(f"size numbers: {np.round(x[3].min(0), 2)} to {np.round(x[3].max(0), 2)} "
          f"(x extent, y extent, z extent, atom count)")

    tr = idx[idx.split == "train"].reset_index(drop=True)
    if LABELLED_ONLY:
        tr = tr[labels_for(tr, terms, chain_terms).sum(1) > 0].reset_index(drop=True)
    plan = batch_plan(tr)
    sizes = np.array([len(b) for b in plan])
    print(f"\nOne epoch = {len(plan):,} batches over {len(tr):,} training chains "
          f"(batch size: smallest {sizes.min()}, median {int(np.median(sizes))}, largest {sizes.max()}; "
          f"{int((sizes == 1).sum())} chains run alone)")


# ------------------------------------------------------------------ step 2: build it, one step
def model_check():
    import time
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    model, opt, train_step, predict_step, how = setup()
    print(f"Trainable numbers (weights): {model.count_params():,}")

    idx = read_index()
    terms, chain_terms = read_labels()
    check_label_coverage(labels_for(idx[idx.split == "train"], terms, chain_terms), "training")
    tr = idx[idx.split == "train"].reset_index(drop=True)
    for label, rows in [("32 median-sized chains", tr.iloc[:32]),
                        ("the single biggest chain", tr.iloc[[int((tr.rows_XY * tr.cols_XY).idxmax())]])]:
        data = load_group(rows)
        x = make_batch(data, rows)
        y = labels_for(rows, terms, chain_terms)
        xt = [tf.convert_to_tensor(a) for a in x]
        t = time.time()
        loss = float(train_step(*xt, tf.convert_to_tensor(y)))
        first = time.time() - t
        t = time.time()
        loss = float(train_step(*xt, tf.convert_to_tensor(y)))
        print(f"{label}: matrices {[tuple(a.shape[1:3]) for a in x[:3]]}, loss {loss:.3f}, "
              f"{first:.1f} s first step, {time.time() - t:.2f} s second")
    mem = tf.config.experimental.get_memory_info("GPU:0")
    print(f"GPU memory peak: {mem['peak'] / 1e9:.1f} GB")


# ------------------------------------------------------------------ step 3: training
def train(quick=False):
    import time
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    out = RESULTS / ("quick_test" if quick else "")
    out.mkdir(parents=True, exist_ok=True)
    idx = read_index()
    terms, chain_terms = read_labels()
    tr = idx[idx.split == "train"].reset_index(drop=True)
    va = idx[idx.split == "valid"].reset_index(drop=True)
    max_epochs, patience = MAX_EPOCHS, PATIENCE
    if quick:                                   # small, fast rehearsal: the numbers mean nothing
        tr = tr[tr.chunk_file.isin(sorted(tr.chunk_file.unique())[:20])].reset_index(drop=True)
        va = va[va.chunk_file.isin(sorted(va.chunk_file.unique())[:5])].reset_index(drop=True)
        max_epochs = 2
    Ytr = labels_for(tr, terms, chain_terms)
    Yva = labels_for(va, terms, chain_terms)
    share = check_label_coverage(Ytr, "training")     # stops here if the label join has failed
    check_label_coverage(Yva, "validation")
    print(f"Labels: {share:.1%} of the training chains carry at least one of the {len(terms)} "
          f"{TASK.upper()} terms ({Ytr.sum(1).mean():.2f} terms per chain on average).")
    if LABELLED_ONLY:                     # CC: an unlabelled chain means "not written down", not "nowhere"
        keep_tr, keep_va = Ytr.sum(1) > 0, Yva.sum(1) > 0
        print(f"Using only chains with a {TASK.upper()} label: train {int(keep_tr.sum()):,} of "
              f"{len(tr):,}, valid {int(keep_va.sum()):,} of {len(va):,}.")
        tr, Ytr = tr[keep_tr].reset_index(drop=True), Ytr[keep_tr]
        va, Yva = va[keep_va].reset_index(drop=True), Yva[keep_va]
        floor = 50 if quick else 1000      # the rehearsal runs on a deliberately small slice
        if len(tr) < floor:
            raise SystemExit(f"Only {len(tr)} training chains left - stopping before the GPU is touched.")

    model, opt, train_step, predict_step, how = setup()
    print(f"Train {len(tr):,} chains, valid {len(va):,} (valid Fmax uses the "
          f"{int((Yva.sum(1) > 0).sum()):,} with labels). Weights: {model.count_params():,}. "
          f"{how}. Dropout {DROPOUT}. Up to {max_epochs} epochs, stop after {patience} without a "
          f"better valid Fmax." + ("   REHEARSAL, nothing to read into the numbers" if quick else ""))

    ckpt = tf.train.Checkpoint(model=model, optimizer=opt)
    manager = tf.train.CheckpointManager(ckpt, str(out / "last_epoch"), max_to_keep=1)
    log_file = out / "training_log.csv"
    log = pd.read_csv(log_file).to_dict("records") if log_file.exists() else []
    if log and manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        print(f"Continuing after epoch {len(log)} "
              f"(best valid Fmax so far {max(r['valid_fmax'] for r in log):.4f})")
    best = max((r["valid_fmax"] for r in log), default=-1.0)
    since_best = (len(log) - 1 - max(range(len(log)), key=lambda i: log[i]["valid_fmax"])) if log else 0

    t0 = time.time()
    rng = np.random.default_rng(len(log))
    for epoch in range(len(log) + 1, max_epochs + 1):
        if since_best >= patience:
            print(f"Stopped: {patience} epochs without a better valid Fmax."); break
        t = time.time()
        losses = [float(train_step(*[tf.convert_to_tensor(a) for a in x], tf.convert_to_tensor(y)))
                  for x, y in prefetch(epoch_batches(tr, Ytr, rng))]
        Pva = predict_all(predict_step, va)
        vloss = float(tf.reduce_mean(tf.keras.losses.binary_crossentropy(Yva, Pva)))
        f, cut = fmax(Yva, Pva)
        improved = f > best
        if improved:
            best, since_best = f, 0
            save_weights(model, out / "best_model.h5")
        else:
            since_best += 1
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
                    "valid_loss": round(vloss, 5), "valid_fmax": round(f, 5), "best_cutoff": cut,
                    "minutes": round((time.time() - t) / 60, 2)})
        pd.DataFrame(log).to_csv(log_file, index=False)
        manager.save()
        print(f"epoch {epoch:2d}: train loss {log[-1]['train_loss']:.4f}, valid loss {vloss:.4f}, "
              f"valid Fmax {f:.4f} (cut-off {cut:.2f})"
              f"{'  * best, saved' if improved else ''}  {log[-1]['minutes']:.1f} min")
    print(f"\nDone. Best valid Fmax {best:.4f} (depth-map run 1: 0.3259). "
          f"Best weights: {out / 'best_model.h5'}. Log: {log_file}. "
          f"{(time.time() - t0) / 60:.0f} min this session.")


# ------------------------------------------------------------------ step 4: test set (blocked)
def test_score():
    import tensorflow as tf
    if "--force" not in sys.argv[1:]:
        print("The GO test set is not to be scored here: it has already been used once (depth-map\n"
              "run 1) and every further use weakens it as an honest held-out set. Compare on valid\n"
              "Fmax. Add --force if you really mean to score it.")
        return
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    weights = RESULTS / "best_model.h5"
    if not weights.exists() and (RESULTS / "best_model.weights.h5").exists():
        weights = RESULTS / "best_model.weights.h5"
    if not weights.exists():
        print(f"No trained model at {weights}. Run --train first."); return
    idx = read_index()
    terms, chain_terms = read_labels()
    te = idx[idx.split == "test"].reset_index(drop=True)
    Yte = labels_for(te, terms, chain_terms)
    model, _, _, predict_step, _ = setup(verbose=False)
    model.load_weights(str(weights))
    P = predict_all(predict_step, te)
    in95 = te.pdb_chain.isin(test_95_chains()).values
    f_all, cut_all = fmax(Yte, P)
    f_95, cut_95 = fmax(Yte[in95], P[in95])
    print(f"TEST Fmax, 95% set ({int(in95.sum()):,} chains): {f_95:.4f} (cut-off {cut_95:.2f})")
    print(f"TEST Fmax, full set ({len(te):,} chains): {f_all:.4f} (cut-off {cut_all:.2f})")
    print("For comparison: GearNet-Edge 0.58, DeepFRI 0.54 (published, MF)")
    np.savez_compressed(RESULTS / "test_scores.npz", chains=te.chain.values, terms=np.array(terms),
                       scores=P.astype(np.float16), labels=Yte.astype(np.int8))
    pd.DataFrame([{"set": "test_95", "n_chains": int(in95.sum()), "fmax": round(f_95, 5), "cutoff": cut_95},
                  {"set": "test_full", "n_chains": len(te), "fmax": round(f_all, 5), "cutoff": cut_all}]
                 ).to_csv(RESULTS / "test_fmax.csv", index=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--cc" in args:
        select_cc(keepall="--keepall" in args)
    if "--hydro" in args:          # must come after --cc: it renames that task's results folder
        select_hydro()
    if "--check" in args:
        check()
    elif "--model" in args:
        model_check()
    elif "--quick" in args:
        train(quick=True)
    elif "--train" in args:
        train()
    elif "--test" in args:
        test_score()
    else:
        print(__doc__)
