"""
preflight.py  -  the checks every model must pass before a long training run
(the author's standing rule, 2026-12-19)

Why this exists
---------------
On 2026-12-18 the 3D voxel control was given twelve hours of GPU and came back with validation
Fmax 0.2547, against 0.2495 for predicting every term at its training rate without looking at
the protein. The matched overfit test then showed the 2D model failing in exactly the same way,
so the cause was a configuration change applied to both, not the 3D representation. Twelve hours
bought a number that meant nothing.

The rule: no full training run until stages 1 to 8 pass and the results have been reported.
And the stages are repeated after any change to normalisation, precision, learning rate,
optimiser, architecture, input representation or loss. Passing yesterday does not carry over.

  Stage 1  input sanity          are the structures loaded correctly
  Stage 2  forward pass          valid outputs of the expected shape
  Stage 3  loss                  finite, and the value an untrained model should give
  Stage 4  gradient              gradients reaching every weight
  Stage 5  weight update         parameters actually changing, optimiser stepping once
  Stage 6  overfit               can it learn 100 proteins (2D and 3D on the SAME 100)
  Stage 7  prediction diversity  are the answers protein-specific
  Stage 8  short validation      does validation behave sensibly over a few epochs
  Stage 9  full training         only after a person has seen stages 1 to 8

Stage 6 across two representations has its own script, code/overfit_2d_vs_3d.py, because the two
models must be given the identical 100 chains. Run that as well whenever a 2D/3D comparison is
the point.

Use. Headless; nothing opens a window.

  python "code/preflight.py" --model 3d --cc1 --norm group --amp
  python "code/preflight.py" --model 2d --cc1            (the original setup)
  python "code/preflight.py" --model 3d --cc1 --stages 1,2,3,4,5,7
  Options: --norm batch|group, --amp, --lr 1e-3, --micro N, --n 100 (overfit set size),
           --updates 300 (overfit updates), --stages 1,2,3 (default: 1-7; 8 is slow)

Exit code is 0 only if every stage attempted passed.
"""
import sys, os, time, json
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runstatus
import stopping
from warmup import LinearWarmup

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
RESULTS = ROOT / "results"


def arg(name, default=None, cast=str):
    a = sys.argv[1:]
    return cast(a[a.index(name) + 1]) if name in a else default


KIND = arg("--model", "3d")
NORM = arg("--norm", "batch")
LR = arg("--lr", 1e-3, float)
MICRO = arg("--micro", 8 if KIND == "3d" else 32, int)
N_OVERFIT = arg("--n", 100, int)
OVERFIT_UPDATES = arg("--updates", 300, int)
EFFECTIVE = 32
AMP = "--amp" in sys.argv[1:]
WARMUP = int(arg("--warmup", 0, int))
EXP2 = "--exp2" in sys.argv[1:]          # Experiment 2's grouped, label-stratified split
TASK = "cc" if ("--cc1" in sys.argv[1:] or EXP2) else "mf"
STAGES = [int(s) for s in arg("--stages", "1,2,3,4,5,6,7").split(",")]
# stage 8's slice: "head" = the first 2,000 train / 300 valid chains, the original behaviour and
# the default, so recorded numbers stay reproducible; "random" = a fixed-seed random draw of the
# same sizes, which makes the frequency floor stage 8 prints comparable with the real run's.
SLICE = arg("--slice", "head")
if SLICE not in ("head", "random"):
    raise SystemExit("--slice takes 'head' or 'random'")

RESULTS_ROWS = []


def stage(num, title, ok, detail, hard=True):
    """Record one stage's verdict. hard=False marks a warning rather than a failure."""
    mark = "PASS" if ok else ("WARN" if not hard else "FAIL")
    RESULTS_ROWS.append({"stage": num, "title": title, "result": mark, "detail": detail})
    print(f"\n  [{mark}] stage {num}: {title}\n        {detail}")
    runstatus.write(RESULTS / f"preflight_{KIND}", script="preflight.py", model=KIND,
                    stage=f"stage {num}: {title}", epoch=num, total_epochs=9,
                    lr=LR, norm=NORM, amp=AMP, micro=MICRO, effective_batch=EFFECTIVE,
                    task=TASK, message=f"[{mark}] {detail[:160]}",
                    level="info" if mark == "PASS" else ("warning" if mark == "WARN" else "error"))
    return ok or not hard


# ---------------------------------------------------------------- shared setup
def setup():
    import tensorflow as tf
    from tensorflow import keras
    import mf_train_nov3d as two_d
    import train_voxel_3d as v3
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    keras.mixed_precision.set_global_policy("mixed_float16" if AMP else "float32")
    two_d.NORM = v3.NORM = NORM
    two_d.TASK = TASK
    v3.select_run("cc1" if TASK == "cc" else "mf")
    two_d.N_TERMS = v3.N_TERMS = v3.N_TERMS
    if TASK == "cc":
        if EXP2 and "exp2" not in getattr(two_d, "RUNS", {}):
            raise SystemExit(
                "This kernel is holding a stale copy of mf_train_nov3d.py from before the\n"
                "Experiment 2 patch, so it does not know the --exp2 run.\n"
                "Restart the Jupyter kernel and run the cell again. Nothing is wrong with the\n"
                "file on disk: `%run \"code/mf_train_nov3d.py\" --exp2 --check`\n"
                "will show the Experiment 2 split loading correctly even while this error stands,\n"
                "because %run reads the file afresh and an import does not.")
        two_d.select_run("exp2" if EXP2 else "cc1")
        two_d.NORM = NORM
    v3.MICRO, v3.ACCUM = MICRO, max(1, EFFECTIVE // MICRO)
    v3.AMP = AMP

    terms, chain_terms = read_mf_labels(TASK)
    if KIND == "3d":
        idx = v3.read_index()
    else:
        idx = two_d.read_index()
    tr = idx[idx.split == "train"].reset_index(drop=True)
    va = idx[idx.split == "valid"].reset_index(drop=True)
    if TASK == "cc":
        tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
        va = va[labelled(va.chain.values, chain_terms)].reset_index(drop=True)
    return dict(tf=tf, keras=keras, two_d=two_d, v3=v3, terms=terms, chain_terms=chain_terms,
                tr=tr, va=va, label_matrix=label_matrix)


def build(s):
    return s["v3"].build_model() if KIND == "3d" else s["two_d"].build_model()


def inputs_for(s, rows):
    """The model's input for these chains, as a list of arrays."""
    if KIND == "3d":
        return [s["v3"].load_grids(rows)]
    return list(s["two_d"].to_inputs(s["two_d"].load_maps(rows)))


def feed(x):
    return x[0] if len(x) == 1 else x


# ---------------------------------------------------------------- stages
def stage1(s):
    """Input sanity: are the structures loaded correctly?"""
    rows = s["tr"].iloc[:16]
    X = inputs_for(s, rows)
    det = []
    ok = True
    for i, a in enumerate(X):
        finite = bool(np.isfinite(a).all())
        ok &= finite
        det.append(f"input {i}: {a.shape} {a.dtype}, {a.min():.3f} to {a.max():.3f}, "
                   f"finite {finite}")
    # nothing should be an empty or constant structure
    first = X[0]
    per = first.reshape(len(rows), -1)
    constant = int((per.std(1) == 0).sum())
    ok &= constant == 0
    det.append(f"{constant} of {len(rows)} structures are constant (must be 0)")
    det.append(f"chains: {', '.join(rows.chain.head(3).tolist())} ...")
    overlap = set(s["tr"].chain.values) & set(s["va"].chain.values)
    det.append(f"train and valid share {len(overlap)} chains")
    ok = ok and not overlap
    return stage(1, "input sanity check", ok, "; ".join(det))


def stage2(s, model):
    """Forward pass: valid outputs of the expected shape."""
    rows = s["tr"].iloc[:8]
    X = inputs_for(s, rows)
    P = model.predict_on_batch(feed(X)).astype(np.float32)
    n_terms = s["v3"].N_TERMS
    ok = (P.shape == (8, n_terms)) and bool(np.isfinite(P).all()) and P.min() >= 0 and P.max() <= 1
    return stage(2, "forward pass", ok,
                 f"output {P.shape}, expected {(8, n_terms)}; values {P.min():.4f} to "
                 f"{P.max():.4f} (sigmoid, so 0 to 1); all finite "
                 f"{bool(np.isfinite(P).all())}; untrained mean {P.mean():.4f}")


def stage3(s, model):
    """Loss: finite, and about what an untrained model should give."""
    tf = s["tf"]
    rows = s["tr"].iloc[:8]
    X = inputs_for(s, rows)
    Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
    P = model.predict_on_batch(feed(X)).astype(np.float32)
    loss = float(tf.reduce_mean(tf.keras.losses.binary_crossentropy(Y, P)))
    # a model that has learnt nothing predicts about 0.5 everywhere -> loss about ln 2 = 0.693.
    # anything near zero at this point means the model is already predicting all-no, which it
    # will also do if the labels are nearly all zero - so this is a sanity range, not a target.
    ok = np.isfinite(loss) and 0.01 < loss < 20
    rate = Y.mean()
    return stage(3, "loss calculation", ok,
                 f"loss {loss:.5f}, finite {bool(np.isfinite(loss))}; labels are {rate * 100:.2f} % "
                 f"positive, so predicting all-no scores about "
                 f"{-np.log(1 - rate) * (1 - rate) - rate * np.log(1e-7):.3f} and predicting 0.5 "
                 f"everywhere scores {np.log(2):.3f}")



def with_smaller_batch(fn, label):
    """Run fn(n) at MICRO proteins, halving on an out-of-memory error down to 1. Returns
    (result, n_used). Training fits at MICRO; these extra tapes sit on top of it."""
    import gc, sys, tensorflow as tf
    n = MICRO // 2 if KIND == "3d" else MICRO
    while True:
        try:
            return fn(n), n
        except tf.errors.ResourceExhaustedError as exc:
            if n == 1:
                raise
            # The failed attempt's activations stay alive while the exception and its traceback
            # hold references to them, so the retry would hit the same wall. Drop both, then
            # collect, before trying again at half the size.
            exc.__traceback__ = None
            del exc
            sys.exc_clear() if hasattr(sys, "exc_clear") else None
            gc.collect()
            n = max(1, n // 2)
            print(f"        {label}: out of memory, freed and retrying with {n} proteins")


def stage4(s, model):
    """Gradient: are gradients reaching every weight?"""
    tf, keras = s["tf"], s["keras"]
    opt = keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    if AMP:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)

    def once(n):
        rows = s["tr"].iloc[:n]
        X = inputs_for(s, rows)
        Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
        with tf.GradientTape() as tape:
            p = model(feed([tf.constant(a) for a in X]), training=True)
            loss = tf.reduce_mean(keras.losses.binary_crossentropy(Y, p))
            target = opt.get_scaled_loss(loss) if AMP else loss
        g = tape.gradient(target, model.trainable_variables)
        return opt.get_unscaled_gradients(g) if AMP else g

    if AMP:
        # the scale only comes down when gradients are applied, so the warm-up must apply them
        for _ in range(3):
            g, _n = with_smaller_batch(once, "gradient flow warm-up")
            opt.apply_gradients(zip(g, model.trainable_variables))
    grads, n_used = with_smaller_batch(once, "gradient flow")
    none_g = [v.name for v, g in zip(model.trainable_variables, grads) if g is None]
    dead = [v.name for v, g in zip(model.trainable_variables, grads)
            if g is not None and float(tf.norm(tf.cast(g, tf.float32))) == 0.0]
    gl = float(tf.linalg.global_norm([tf.cast(g, tf.float32) for g in grads if g is not None]))
    zero_frac = float(np.mean([float(tf.math.count_nonzero(g)) / float(tf.size(g))
                               for g in grads if g is not None]))
    ok = not none_g and not dead and np.isfinite(gl) and gl > 0
    return stage(4, "gradient flow", ok,
                 f"global gradient norm {gl:.4e}; {len(none_g)} weights get no gradient, "
                 f"{len(dead)} get an all-zero one, of {len(model.trainable_variables)}; "
                 f"{zero_frac * 100:.1f} % of gradient entries are non-zero on average, "
                 f"measured on {n_used} proteins"
                 + (f"; dead: {dead[:4]}" if dead else ""))


def stage5(s, model):
    """Weight update: are parameters actually changing, and does the optimiser step once?"""
    tf, keras = s["tf"], s["keras"]
    from accum import make_accum_step
    accum = max(1, EFFECTIVE // MICRO)
    rows = s["tr"].iloc[:EFFECTIVE]
    X = inputs_for(s, rows)
    Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
    opt = keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    if AMP:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(model, opt, keras.losses.binary_crossentropy, accum)

    def one_update():
        for k in range(accum):
            sl = slice(k * MICRO, (k + 1) * MICRO)
            step(feed([tf.constant(a[sl]) for a in X]), tf.constant(Y[sl]),
                 k == 0, k == accum - 1)

    warm = 0
    if AMP:
        # the scaler skips its first step or two by design; those are not the step we are testing
        for _ in range(3):
            one_update()
            warm += 1
    before = [v.numpy().copy() for v in model.trainable_variables]
    one_update()
    moved = [float(np.abs(v.numpy() - b).max()) for v, b in zip(model.trainable_variables, before)]
    frozen = [v.name for v, d in zip(model.trainable_variables, moved) if d == 0.0]
    inner = opt.inner_optimizer if AMP else opt
    iters = int(inner.iterations.numpy())
    ok = not frozen and iters == warm + 1
    return stage(5, "weight update", ok,
                 f"{len(moved) - len(frozen)} of {len(moved)} weight tensors changed after one "
                 f"accumulated update of {accum} x {MICRO}; largest change {max(moved):.3e}; "
                 f"optimiser stepped {iters} time(s), expected {warm + 1}"
                 + (f"; frozen: {frozen[:4]}" if frozen else ""))


def stage6(s, model):
    """Overfit: can it learn N proteins? For a 2D/3D comparison use overfit_2d_vs_3d.py so both
    models get the identical set."""
    tf, keras = s["tf"], s["keras"]
    from accum import make_accum_step
    from mf_train_nov3d import fmax
    accum = max(1, EFFECTIVE // MICRO)
    rows = s["tr"].iloc[:N_OVERFIT].reset_index(drop=True)
    X = inputs_for(s, rows)
    Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
    opt = keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    if AMP:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(model, opt, keras.losses.binary_crossentropy, accum)
    rng = np.random.default_rng(0)
    print(f"        {N_OVERFIT} proteins, {OVERFIT_UPDATES} updates "
          f"({OVERFIT_UPDATES * EFFECTIVE / N_OVERFIT:.0f} passes). This is the slow stage.")
    t0, u, hist = time.time(), 0, []
    while u < OVERFIT_UPDATES:
        order = rng.permutation(N_OVERFIT)
        for b in range(0, N_OVERFIT, EFFECTIVE):
            if u >= OVERFIT_UPDATES:
                break
            w = order[b:b + EFFECTIVE]
            if len(w) < EFFECTIVE:
                w = np.concatenate([w, order[:EFFECTIVE - len(w)]])
            u += 1
            for k in range(accum):
                mw = w[k * MICRO:(k + 1) * MICRO]
                step(feed([tf.constant(a[mw]) for a in X]), tf.constant(Y[mw]),
                     k == 0, k == accum - 1)
            if u % max(1, OVERFIT_UPDATES // 10) == 0:
                P = np.concatenate([model.predict_on_batch(feed([a[i:i + MICRO] for a in X]))
                                    for i in range(0, N_OVERFIT, MICRO)]).astype(np.float32)
                f, _ = fmax(Y, P)
                hist.append((u, f, float(P.std(0).mean())))
                print(f"        update {u:4d}: train Fmax {f:.4f}, between-protein spread "
                      f"{P.std(0).mean():.6f}, {(time.time() - t0) / 60:.1f} min")
    f_end = hist[-1][1] if hist else 0.0
    ok = f_end > 0.9
    return stage(6, f"overfit {N_OVERFIT} proteins", ok,
                 f"training Fmax after {OVERFIT_UPDATES} updates: {f_end:.4f} "
                 f"(a sound model reaches above 0.9 on a set this small). "
                 f"{'' if ok else 'Do NOT add epochs to fix this - find the cause.'}")


def stage7(s, model):
    """Prediction diversity: are the answers protein-specific?"""
    rows = s["tr"].iloc[:64]
    X = inputs_for(s, rows)
    P = np.concatenate([model.predict_on_batch(feed([a[i:i + 8] for a in X]))
                        for i in range(0, 64, 8)]).astype(np.float32)
    spread = P.std(0)
    Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
    base = Y.mean(0)
    to_base = float(np.abs(P.mean(0) - base).mean())
    identical = int((spread == 0).sum())
    # a trained model should separate proteins by much more than the float noise floor
    ok = spread.mean() > 1e-4 and identical == 0
    return stage(7, "prediction diversity", ok,
                 f"spread of each score across 64 different proteins: mean {spread.mean():.6f}, "
                 f"largest {spread.max():.6f}; {identical} of {len(spread)} scores are identical "
                 f"for every protein; the average prediction sits {to_base:.5f} from the training "
                 f"base rates. A spread near zero means the model is ignoring its input.",
                 hard=True)


def stage8(s, model):
    """Short validation run: does validation behave sensibly? Three epochs on a slice."""
    tf, keras = s["tf"], s["keras"]
    from accum import make_accum_step
    from mf_train_nov3d import fmax
    accum = max(1, EFFECTIVE // MICRO)
    if SLICE == "random":
        pick = np.random.default_rng(0)
        tr = s["tr"].iloc[pick.permutation(len(s["tr"]))[:2000]].reset_index(drop=True)
        va = s["va"].iloc[pick.permutation(len(s["va"]))[:300]].reset_index(drop=True)
    else:
        tr = s["tr"].iloc[:2000].reset_index(drop=True)
        va = s["va"].iloc[:300].reset_index(drop=True)
    Xva = inputs_for(s, va)
    Yva = s["label_matrix"](va.chain.values, s["terms"], s["chain_terms"])
    Ytr = s["label_matrix"](tr.chain.values, s["terms"], s["chain_terms"])
    opt = keras.optimizers.Adam(LinearWarmup(LR, WARMUP) if WARMUP else LR)
    if AMP:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(model, opt, keras.losses.binary_crossentropy, accum)
    rng = np.random.default_rng(0)
    fs, vls, sps = [], [], []
    for ep in range(1, 4):
        order = rng.permutation(len(tr))
        for b in range(0, len(order) - EFFECTIVE + 1, EFFECTIVE):
            w = order[b:b + EFFECTIVE]
            Xb = inputs_for(s, tr.iloc[w])
            for k in range(accum):
                sl = slice(k * MICRO, (k + 1) * MICRO)
                step(feed([tf.constant(a[sl]) for a in Xb]), tf.constant(Ytr[w][sl]),
                     k == 0, k == accum - 1)
        P = np.concatenate([model.predict_on_batch(feed([a[i:i + MICRO] for a in Xva]))
                            for i in range(0, len(va), MICRO)]).astype(np.float32)
        f, _ = fmax(Yva, P)
        # validation loss, on chains the model never trains on
        eps = np.float32(1e-7)
        Pc = np.clip(P, eps, 1 - eps)
        vloss = float(-np.mean(Yva * np.log(Pc) + (1 - Yva) * np.log(1 - Pc)))
        spread = float(P.std(axis=0).mean())
        fs.append(f); vls.append(vloss); sps.append(spread)
        print(f"        epoch {ep}: validation Fmax {f:.4f}, validation loss {vloss:.5f}, "
              f"between-protein spread {spread:.5f}, on {len(va)} held-out chains")
    floor = stopping.frequency_floor(Ytr, Yva, fmax)
    ok = (all(np.isfinite(fs)) and all(np.isfinite(vls)) and max(fs) > 0
          and min(sps) > 0)
    return stage(8, "short validation run", ok,
                 f"validation Fmax {', '.join(f'{f:.4f}' for f in fs)}; "
                 f"validation loss {', '.join(f'{v:.5f}' for v in vls)}; "
                 f"spread {', '.join(f'{v:.5f}' for v in sps)}; "
                 f"frequency floor {floor:.4f} (on this {SLICE} slice of "
                 f"{len(tr)} train / {len(va)} valid chains)")


# ---------------------------------------------------------------- main
def main():
    print(f"Pre-training validation, {KIND.upper()} model, task {TASK.upper()}, "
          f"{NORM} normalisation, {'mixed' if AMP else 'float32'} precision, learning rate "
          f"{LR:.0e}, micro-batch {MICRO} of an effective {EFFECTIVE}.")
    print(f"Stages to run: {STAGES}")
    s = setup()
    model = build(s)
    print(f"Model built: {model.count_params():,} weights.")

    allok = True
    if 1 in STAGES:
        allok &= stage1(s)
    if 2 in STAGES:
        allok &= stage2(s, model)
    if 3 in STAGES:
        allok &= stage3(s, model)
    if 4 in STAGES:
        allok &= stage4(s, model)
    if 5 in STAGES:
        allok &= stage5(s, model)
    if 7 in STAGES:
        allok &= stage7(s, model)       # before stage 6, on the barely-trained model
    if 6 in STAGES:
        allok &= stage6(s, model)
        if 7 in STAGES:
            print("\n  re-checking stage 7 after the overfit attempt:")
            allok &= stage7(s, model)
    if 8 in STAGES:
        allok &= stage8(s, model)

    df = pd.DataFrame(RESULTS_ROWS)
    tag = (f"{KIND}_{'exp2' if EXP2 else TASK}_{NORM}{'_amp' if AMP else ''}_lr{LR:.0e}"
           + (f"_warm{WARMUP}" if WARMUP else ""))
    out = RESULTS / f"preflight_{tag}.csv"
    # A run of a few stages must not wipe the stages measured earlier: merge on stage number,
    # newest measurement winning, and timestamp each row so the report says when it was taken.
    import datetime as _dt
    df["measured_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    if out.exists():
        try:
            old_df = pd.read_csv(out)
            keep = old_df[~old_df["stage"].isin(df["stage"])]
            df = pd.concat([keep, df]).sort_values("stage").reset_index(drop=True)
        except Exception as e:
            print(f"  (could not merge the previous report: {e})")
    df.to_csv(out, index=False)
    print(f"\n{'=' * 78}")
    print(df.to_string(index=False))
    print(f"\nSaved {out}")
    print(f"\nOVERALL: {'PASS - stage 9 (full training) may be proposed to the author' if allok else 'FAIL - do not start a full run'}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    if "--help" in sys.argv[1:] or len(sys.argv) == 1:
        print(__doc__)
    else:
        main()
