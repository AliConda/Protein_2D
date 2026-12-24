"""
diagnose_voxel_3d.py  -  why is the 3D voxel pilot barely above the frequency floor?
(the checks the author asked for, 2026-12-18)

The pilot (results/voxel3d_cc_group_amp_seed1) reached validation Fmax 0.2547 at epoch 16 and
went flat, with training loss stalled from about epoch 5. The frequency floor - predicting every
term at its training rate and never looking at the protein - is 0.2495. So the model may not be
learning from the input at all.

Each check below is one sub-command, so a failed one can be re-run on its own.

  --curves     training loss, training Fmax and validation Fmax across the pilot's epochs
  --shapes     the spatial size after every convolution and pooling step (no GPU)
  --data       occupancy sparsity, voxel values, label mapping, input normalisation (no GPU)
  --grads      gradient norms layer by layer: are gradients flowing, and do they underflow
               in float16 without loss scaling
  --updates    does one accumulated update equal one true batch of 32, and do the weights
               actually move
  --lr         loss after a few steps at several learning rates, to see whether 1e-3 suits
               the 3D model with group normalisation
  --overfit    THE IMPORTANT ONE. Train on a fixed 128 proteins over and over. A sound model
               must drive the training loss towards zero and the training Fmax towards 1 on
               128 examples. If it cannot, the problem is the implementation or the
               optimisation, not the epoch count.

  python "code/diagnose_voxel_3d.py" --cc1 --curves --shapes --data
  python "code/diagnose_voxel_3d.py" --cc1 --grads --updates --lr
  python "code/diagnose_voxel_3d.py" --cc1 --overfit
  Add --amp to any of them to test under mixed precision, and --noscale to test mixed
  precision WITHOUT loss scaling, which is what the pilot ran.

Nothing here opens a window; pictures are saved to results/.
"""
import sys, os, time, json
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
RESULTS = ROOT / "results"
PILOT = RESULTS / "voxel3d_cc_group_amp_seed1"

ARGS = sys.argv[1:]
NO_GPU = not any(a in ARGS for a in ("--grads", "--updates", "--lr", "--overfit", "--curves", "--collapse"))
if NO_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # shapes and data need no GPU: leave it free


def banner(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


# ---------------------------------------------------------------- --curves
def curves(v3):
    banner("1. Training loss, training Fmax and validation Fmax across the pilot")
    log = PILOT / "training_log.csv"
    if not log.exists():
        print(f"No log at {log}"); return
    t = pd.read_csv(log)
    print(f"{len(t)} epochs. Validation Fmax: best {t.valid_fmax.max():.4f} at epoch "
          f"{int(t.loc[t.valid_fmax.idxmax(), 'epoch'])}, last {t.valid_fmax.iloc[-1]:.4f}.")
    print(f"Training loss: {t.train_loss.iloc[0]:.5f} at epoch 1 -> {t.train_loss.iloc[-1]:.5f} "
          f"at epoch {len(t)}; it fell {t.train_loss.iloc[0] - t.train_loss.iloc[-1]:.5f} in all, "
          f"of which {t.train_loss.iloc[0] - t.train_loss.iloc[4]:.5f} in the first five epochs.")
    print(f"\n{'epoch':>5} {'train loss':>11} {'valid loss':>11} {'valid Fmax':>11} {'min':>6} {'GPU MB':>8} {'spill':>5}")
    for _, r in t.iterrows():
        print(f"{int(r.epoch):5d} {r.train_loss:11.5f} {r.valid_loss:11.5f} {r.valid_fmax:11.5f} "
              f"{r.minutes:6.1f} {r.gpu_peak_MB:8,.0f} {int(r.spill):5d}")

    # training Fmax was never logged; measure it now with the saved best weights, so we can see
    # whether the model fits the training set any better than the validation set
    w = PILOT / "best_model.h5"
    if not w.exists():
        print("\nNo saved weights yet, so training Fmax cannot be measured."); return
    import tensorflow as tf
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled, fmax
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
    sub = tr.iloc[:1298].reset_index(drop=True)      # same count as the validation set
    v3.AMP = "--amp" in ARGS
    v3.set_precision()
    m = v3.build_model()
    m.load_weights(str(w))
    P = v3.predict(m, v3.load_packed(sub))
    Y = label_matrix(sub.chain.values, terms, chain_terms)
    f_tr, c_tr = fmax(Y, P)
    print(f"\nTraining Fmax of the saved best model, on {len(sub):,} training chains: {f_tr:.4f} "
          f"(cut-off {c_tr:.2f})")
    print(f"Validation Fmax of the same weights: {t.valid_fmax.max():.4f}")
    print("If these two are about equal and both near the frequency floor, the model is not\n"
          "fitting even the data it was trained on - that is underfitting, not overfitting.")


# ---------------------------------------------------------------- --shapes
def shapes(v3):
    banner("2. Spatial size after every convolution and pooling step")
    import tensorflow as tf
    v3.AMP = False
    m = v3.build_model()
    tot = 0
    print(f"{'layer':44} {'output shape':24} {'values a protein':>17}")
    for l in m.layers:
        try:
            s = tuple(l.output_shape[1:])
        except Exception:
            continue
        n = int(np.prod(s))
        tot += n
        print(f"{l.name[:43]:44} {str(s):24} {n:17,}")
    print(f"\nActivation values held per protein, all layers: {tot:,}")
    print(f"Weights: {m.count_params():,}")
    last_conv = [l for l in m.layers if "conv" in l.name.lower()][-1]
    print(f"\nLast convolution output: {tuple(last_conv.output_shape[1:])} - the global average "
          f"pool averages over {int(np.prod(last_conv.output_shape[1:-1])):,} positions.")
    print("192 -> stem stride 2 -> 96 -> max pool stride 2 -> 48 -> 48 -> 24 -> 12 -> 6.\n"
          "That is the same number of halvings as the 2D model, so the final feature map is 6^3\n"
          "where the 2D one is 6^2. Nothing collapses to a single voxel, so shape is not the fault.")


# ---------------------------------------------------------------- --data
def data(v3):
    banner("3. Occupancy sparsity, voxel values, label mapping, input normalisation")
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
    print(f"Training chains with a {v3.TASK.upper()} label: {len(tr):,}")

    rows = tr.iloc[:64]
    X = v3.load_grids(rows)
    print(f"\nInput batch {X.shape} {X.dtype}")
    print(f"  values present: {np.unique(X)}")
    print(f"  mean {X.mean():.6f}  (so {X.mean() * 100:.3f} % of every input is non-zero)")
    print(f"  per protein: min {X.mean(axis=(1,2,3,4)).min() * 100:.3f} %, "
          f"max {X.mean(axis=(1,2,3,4)).max() * 100:.3f} % filled")
    print(f"  any protein entirely empty? {bool((X.sum(axis=(1,2,3,4)) == 0).any())}")
    print("\nFor comparison the 2D input is depth/192 with -1 for a miss, so EVERY pixel carries a\n"
          "value. Here 99.7 % of the input is exactly 0 and the network has to find the 0.3 %.\n"
          "That is a property of the representation, not a bug, but it is why the first layer\n"
          "sees almost no signal and why the learning rate may need to differ.")

    Y = label_matrix(rows.chain.values, terms, chain_terms)
    print(f"\nLabels {Y.shape} {Y.dtype}: values {np.unique(Y)}, "
          f"{Y.sum(1).mean():.2f} labels a chain, every chain has at least one: "
          f"{bool((Y.sum(1) > 0).all())}")
    # the label mapping must be the one the 2D runs used: same chain -> same label row
    import mf_train_nov3d as two_d
    di = pd.read_csv(ROOT / "data" / "depth_maps_192" / "index.csv")
    di = di[di.status == "ok"].reset_index(drop=True)
    dtr = di[di.split == "train"].reset_index(drop=True)
    dtr = dtr[labelled(dtr.chain.values, chain_terms)].reset_index(drop=True)
    same = len(dtr) == len(tr) and (dtr.chain.values == tr.chain.values).all()
    print(f"Same training chains in the same order as the 2D run: {same}")
    Yd = label_matrix(dtr.chain.values[:64], terms, chain_terms)
    print(f"Identical label matrix for the first 64: {bool((Yd == Y).all())}")

    full = label_matrix(tr.chain.values, terms, chain_terms)
    freq = full.mean(0)
    print(f"\nTerm frequencies in training: min {freq.min():.5f}, median {np.median(freq):.5f}, "
          f"max {freq.max():.5f}. {int((freq == 0).sum())} terms never appear.")
    print(f"Predicting every term at its training rate gives validation Fmax 0.2495 (measured\n"
          f"earlier). The pilot reached 0.2547, which is {0.2547 - 0.2495:+.4f} on that floor.")


# ---------------------------------------------------------------- --grads
def grad_report(v3, amp, scale, tag):
    """Gradient norms for one setting. Returns (total norm, share of weights with zero gradient)."""
    import tensorflow as tf
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled
    tf.keras.backend.clear_session()
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if amp else "float32")
    m = v3.build_model()
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True).iloc[:v3.MICRO]
    X = tf.constant(v3.load_grids(tr))
    Y = tf.constant(label_matrix(tr.chain.values, terms, chain_terms))

    opt = tf.keras.optimizers.Adam(1e-3)
    if scale:
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    with tf.GradientTape() as tape:
        p = m(X, training=True)
        loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(Y, p))
        g_loss = opt.get_scaled_loss(loss) if scale else loss
    grads = tape.gradient(g_loss, m.trainable_variables)
    if scale:
        grads = opt.get_unscaled_gradients(grads)

    norms, zeros, total = [], 0, 0
    for v, g in zip(m.trainable_variables, grads):
        if g is None:
            norms.append((v.name, None, None)); continue
        gn = float(tf.norm(tf.cast(g, tf.float32)))
        nz = int(tf.math.count_nonzero(g))
        norms.append((v.name, gn, nz / int(tf.size(g))))
        zeros += int(tf.size(g)) - nz
        total += int(tf.size(g))
    gl = tf.linalg.global_norm([tf.cast(g, tf.float32) for g in grads if g is not None])
    print(f"\n{tag}")
    print(f"  loss {float(loss):.5f}   global gradient norm {float(gl):.3e}   "
          f"gradient entries exactly zero: {zeros / total * 100:.2f} %")
    first = [n for n in norms if "stem" in n[0]]
    last = [n for n in norms if "scores" in n[0]]
    for nm, gn, frac in first + last:
        print(f"    {nm:38} norm {gn if gn is None else f'{gn:.3e}':>12}  "
              f"non-zero {'-' if frac is None else f'{frac * 100:6.2f} %'}")
    dead = [n for n, gn, _ in norms if gn is not None and gn == 0.0]
    print(f"  weight tensors with an all-zero gradient: {len(dead)} of {len(norms)}")
    return float(gl), zeros / total


def grads(v3):
    banner("4. Are gradients flowing, and do they underflow without loss scaling?")
    print("The pilot set the mixed_float16 policy but built its optimiser by hand and called\n"
          "apply_gradients directly. Keras only adds loss scaling automatically through\n"
          "model.compile(); in a hand-written loop it must be added explicitly. Without it,\n"
          "small float16 gradients underflow to zero. This compares the three cases.")
    a, za = grad_report(v3, amp=False, scale=False, tag="A. float32, no scaling (the reference)")
    b, zb = grad_report(v3, amp=True, scale=False, tag="B. mixed precision, NO loss scaling  <-- what the pilot ran")
    c, zc = grad_report(v3, amp=True, scale=True, tag="C. mixed precision WITH loss scaling (the fix)")
    print(f"\nGlobal gradient norm: float32 {a:.3e}, mixed without scaling {b:.3e}, "
          f"mixed with scaling {c:.3e}")
    print(f"Share of gradient entries that are exactly zero: {za * 100:.2f} %, {zb * 100:.2f} %, "
          f"{zc * 100:.2f} %")
    if zb > za + 0.05 or (a > 0 and b < a * 0.5):
        print("\nVERDICT: mixed precision without loss scaling is losing gradient. That is a bug in\n"
              "the pilot, not a property of the 3D representation.")
    else:
        print("\nVERDICT: loss scaling is not the explanation; the gradients survive float16 here.")


# ---------------------------------------------------------------- --updates
def updates(v3):
    banner("5. Does one accumulated update equal one true batch of 32, and do weights move?")
    import tensorflow as tf
    from accum import make_accum_step
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled
    tf.keras.backend.clear_session()
    tf.keras.mixed_precision.set_global_policy("float32")
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True).iloc[:32]
    X = v3.load_grids(tr)
    Y = label_matrix(tr.chain.values, terms, chain_terms)

    # gradient of one batch of 32, in one go
    m = v3.build_model()
    w0 = [v.numpy().copy() for v in m.trainable_variables]
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(Y, m(X, training=True)))
    whole = [g.numpy() if g is not None else None for g in tape.gradient(loss, m.trainable_variables)]

    # the same 32, as 4 micro-batches of 8, accumulated
    acc = [np.zeros_like(w) for w in w0]
    for k in range(4):
        s = slice(k * 8, (k + 1) * 8)
        with tf.GradientTape() as tape:
            l = tf.reduce_mean(tf.keras.losses.binary_crossentropy(Y[s], m(X[s], training=True)))
        for i, g in enumerate(tape.gradient(l, m.trainable_variables)):
            if g is not None:
                acc[i] += g.numpy()
    acc = [a / 4 for a in acc]
    diffs = [np.abs(a - w).max() / max(np.abs(w).max(), 1e-12)
             for a, w in zip(acc, whole) if w is not None]
    print(f"Largest relative difference between the accumulated gradient and the true batch-32\n"
          f"gradient, over all {len(diffs)} weight tensors: {max(diffs):.3e}")
    print("  (not exactly zero because batch normalisation and group normalisation standardise\n"
          "   within whatever is in front of them - with group normalisation this should be tiny)")

    # do the weights actually move?
    opt = tf.keras.optimizers.Adam(1e-3)
    step = make_accum_step(m, opt, tf.keras.losses.binary_crossentropy, 4)
    for k in range(4):
        s = slice(k * 8, (k + 1) * 8)
        step(tf.constant(X[s]), tf.constant(Y[s]), k == 0, k == 3)
    moved = [np.abs(v.numpy() - w).max() for v, w in zip(m.trainable_variables, w0)]
    n_moved = sum(1 for d in moved if d > 0)
    print(f"\nAfter one accumulated update: {n_moved} of {len(moved)} weight tensors changed, "
          f"largest change {max(moved):.3e}, smallest non-zero {min(d for d in moved if d > 0):.3e}")
    print(f"Optimiser step counter: {int(opt.iterations.numpy())} (must be 1 after one update, "
          f"not 4)")
    if n_moved < len(moved):
        print(f"  {len(moved) - n_moved} tensors did NOT move - look at which ones.")
        for (v, _), d in zip(zip(m.trainable_variables, w0), moved):
            if d == 0:
                print(f"    {v.name}")


# ---------------------------------------------------------------- --lr
def lr_sweep(v3):
    banner("6. Is 1e-3 the right learning rate for the 3D model with group normalisation?")
    import tensorflow as tf
    from accum import make_accum_step
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled, fmax
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True).iloc[:128]
    X = v3.load_grids(tr)
    Y = label_matrix(tr.chain.values, terms, chain_terms)
    print(f"20 accumulated updates on the same 128 proteins, at each learning rate.\n"
          f"A rate that works should bring the loss down on data it sees twenty times over.")
    print(f"\n{'learning rate':>14} {'loss at start':>14} {'loss at end':>12} {'fell by':>9}")
    out = {}
    for lr in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy("mixed_float16" if v3.AMP else "float32")
        m = v3.build_model()
        opt = tf.keras.optimizers.Adam(lr)
        if v3.AMP and "--noscale" not in ARGS:
            opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
        step = make_accum_step(m, opt, tf.keras.losses.binary_crossentropy, 4)
        first = last = None
        for it in range(20):
            ls = []
            for k in range(4):
                s = slice((k * 8 + it * 32) % 128, (k * 8 + it * 32) % 128 + 8)
                ls.append(float(step(tf.constant(X[s]), tf.constant(Y[s]), k == 0, k == 3)))
            if it == 0:
                first = float(np.mean(ls))
            last = float(np.mean(ls))
        out[lr] = (first, last)
        print(f"{lr:14.0e} {first:14.5f} {last:12.5f} {first - last:9.5f}")
    best = min(out, key=lambda k: out[k][1])
    print(f"\nLowest loss after 20 updates: learning rate {best:.0e}. The 2D runs use 1e-3.")
    return out


# ---------------------------------------------------------------- --overfit
def overfit(v3, n=128, updates_max=400):
    banner(f"7. Can the 3D model overfit {n} proteins? (the decisive check)")
    import tensorflow as tf
    from accum import make_accum_step
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled, fmax
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    scale = v3.AMP and "--noscale" not in ARGS
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if v3.AMP else "float32")
    print(f"Mixed precision {'ON' if v3.AMP else 'off'}, loss scaling {'ON' if scale else 'OFF'}, "
          f"learning rate {v3.LR:.0e}, {v3.ACCUM} x {v3.MICRO} = {v3.EFFECTIVE_BATCH} a update.")
    print("A model that is implemented and optimising correctly must drive the loss towards zero\n"
          "and Fmax towards 1 on a set this small. It is allowed - expected - to be useless on\n"
          "anything else; that is the point.")

    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True).iloc[:n]
    X = v3.load_grids(tr)
    Y = label_matrix(tr.chain.values, terms, chain_terms)
    print(f"\n{n} proteins, {Y.sum(1).mean():.2f} labels each, "
          f"{int((Y.sum(0) > 0).sum())} of {Y.shape[1]} terms represented.")

    m = v3.build_model()
    opt = tf.keras.optimizers.Adam(v3.LR)
    if scale:
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(m, opt, tf.keras.losses.binary_crossentropy, v3.ACCUM)

    hist = []
    t0 = time.time()
    per_pass = n // v3.EFFECTIVE_BATCH
    for u in range(1, updates_max + 1):
        b = ((u - 1) % per_pass) * v3.EFFECTIVE_BATCH
        ls = []
        for k in range(v3.ACCUM):
            s = slice(b + k * v3.MICRO, b + (k + 1) * v3.MICRO)
            ls.append(float(step(tf.constant(X[s]), tf.constant(Y[s]),
                                 k == 0, k == v3.ACCUM - 1)))
        if u % (per_pass * 5) == 0 or u == 1:
            P = v3.predict(m, None) if False else np.concatenate(
                [m.predict_on_batch(X[i:i + v3.MICRO]) for i in range(0, n, v3.MICRO)])
            f, cut = fmax(Y, P)
            hist.append({"update": u, "pass": u // per_pass, "loss": float(np.mean(ls)),
                         "train_fmax": f, "cutoff": cut,
                         "pred_min": float(P.min()), "pred_max": float(P.max()),
                         "minutes": round((time.time() - t0) / 60, 2)})
            print(f"  update {u:4d} (pass {u // per_pass:3d}): loss {np.mean(ls):.5f}, "
                  f"train Fmax {f:.4f} (cut-off {cut:.2f}), "
                  f"scores {P.min():.3f} to {P.max():.3f}, {(time.time() - t0) / 60:.1f} min")
    df = pd.DataFrame(hist)
    out = RESULTS / f"diag_overfit_{n}{'_amp' if v3.AMP else ''}{'_noscale' if not scale and v3.AMP else ''}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    f_end = df.train_fmax.iloc[-1]
    print(f"\nAfter {updates_max} updates on the same {n} proteins: training loss "
          f"{df.loss.iloc[0]:.5f} -> {df.loss.iloc[-1]:.5f}, training Fmax "
          f"{df.train_fmax.iloc[0]:.4f} -> {f_end:.4f}.")
    if f_end > 0.9:
        print("PASS: the model can fit a small set, so the architecture and the optimisation are\n"
              "sound. The full-run result is then about capacity, learning rate or epochs.")
    elif f_end > 0.5:
        print("PARTIAL: it is learning, but slowly. Suspect the learning rate or the schedule\n"
              "before the implementation.")
    else:
        print("FAIL: the model cannot fit even 128 proteins it sees hundreds of times. Something\n"
              "is wrong in the implementation or the optimisation. Do NOT just add epochs.")
    return df


# ---------------------------------------------------------------- --collapse
def collapse(v3):
    """Does the network's answer depend on which protein went in?

    Training loss fell from 0.82 at initialisation to 0.080 in the pilot's first epoch and then
    did not move, and validation Fmax sat on the frequency floor. That is what it looks like when
    the output stops depending on the input: the quickest way to a loss of 0.068 is to predict
    every term at its base rate for every protein and ignore the protein. This measures whether
    that is what happened, in the 512 pooled features and in the 320 scores.
    """
    banner("8. Has the network's output stopped depending on the input?")
    import tensorflow as tf
    from tensorflow import keras
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    idx = v3.read_index()
    terms, chain_terms = read_mf_labels(v3.TASK)
    tr = idx[idx.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True).iloc[:64]
    X = v3.load_grids(tr)
    print(f"64 different training proteins, {X.mean() * 100:.3f} % of each grid filled.")

    for tag, weights in [("untrained (fresh weights)", None),
                         ("the pilot's saved best model", PILOT / "best_model.h5")]:
        if weights is not None and not weights.exists():
            continue
        tf.keras.backend.clear_session()
        keras.mixed_precision.set_global_policy("mixed_float16" if v3.AMP else "float32")
        m = v3.build_model()
        if weights is not None:
            m.load_weights(str(weights))
        feat = keras.Model(m.input, m.get_layer("features").output)
        F = np.concatenate([feat.predict_on_batch(X[i:i + 8]) for i in range(0, 64, 8)]).astype(np.float32)
        P = np.concatenate([m.predict_on_batch(X[i:i + 8]) for i in range(0, 64, 8)]).astype(np.float32)
        # how much of each feature's variation is between proteins rather than nothing at all
        spread = F.std(0)                       # across the 64 proteins, per feature
        level = np.abs(F.mean(0)) + 1e-9
        pspread = P.std(0)
        print(f"\n{tag}")
        print(f"  512 pooled features: mean value {F.mean():.5f}, "
              f"spread across proteins {spread.mean():.6f} "
              f"(relative {np.median(spread / level):.4f})")
        print(f"    features that are identical for all 64 proteins: "
              f"{int((spread == 0).sum())} of 512")
        print(f"    features whose spread is under 1 % of their level: "
              f"{int((spread / level < 0.01).sum())} of 512")
        print(f"  320 scores: spread across proteins {pspread.mean():.6f}, "
              f"largest {pspread.max():.6f}")
        print(f"    scores identical for all 64 proteins: {int((pspread == 0).sum())} of 320")
        # the clinching number: how far apart are two proteins' answers, against how far
        # a protein's answer is from the average answer
        d = np.abs(P - P.mean(0)).mean()
        print(f"    mean distance of a protein's scores from the average scores: {d:.6f}")
        if weights is not None:
            Y = label_matrix(tr.chain.values, terms, chain_terms)
            base = Y.mean(0)
            print(f"    mean distance of the average scores from the training base rates: "
                  f"{np.abs(P.mean(0) - base).mean():.6f}")
            print("    (if the first is tiny and the second is tiny too, the model is emitting the\n"
                  "     base rates for every protein - it has stopped reading the input)")


if __name__ == "__main__":
    import train_voxel_3d as v3
    v3.select_run("cc1" if "--cc1" in ARGS else "mf")
    if "--amp" in ARGS:
        v3.AMP = True
    if "--norm" in ARGS:
        v3.NORM = ARGS[ARGS.index("--norm") + 1]
    if "--micro" in ARGS:
        v3.MICRO = int(ARGS[ARGS.index("--micro") + 1])
        v3.ACCUM = max(1, v3.EFFECTIVE_BATCH // v3.MICRO)
    if "--lr-value" in ARGS:
        v3.LR = float(ARGS[ARGS.index("--lr-value") + 1])
    ran = False
    for flag, fn in [("--curves", curves), ("--shapes", shapes), ("--data", data),
                     ("--grads", grads), ("--updates", updates), ("--lr", lr_sweep),
                     ("--overfit", overfit), ("--collapse", collapse)]:
        if flag in ARGS:
            fn(v3); ran = True
    if not ran:
        print(__doc__)
