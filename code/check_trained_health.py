"""Are gradients and weight updates still healthy AFTER training?

Preflight checks a freshly built model. The author asked whether they *remain* healthy, which is a
different question: a model can start fine and later saturate, so this loads the trained weights
of a finished run and measures the same things on them.

  python code/check_trained_health.py --model 3d --cc1 --norm group --amp --lr 2e-4 \
         --run voxel3d_cc_group_amp_lr0.0002_ep10_seed1
"""
import os, sys
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

sys.argv = sys.argv + ["--stages", "0"]          # preflight: build only, run nothing
import preflight as pf

RUN = None
for i, a in enumerate(sys.argv):
    if a == "--run":
        RUN = sys.argv[i + 1]
assert RUN, "pass --run <folder under results/>"

s = pf.setup()
model = pf.build(s)
tf, keras = s["tf"], s["keras"]
root = pf.RESULTS / RUN

# load the best weights this run saved
h5 = root / "best_model.h5"
if h5.exists():
    model.load_weights(str(h5))
    print(f"loaded {h5.name}")
else:
    ck = tf.train.latest_checkpoint(str(root / "last_epoch"))
    tf.train.Checkpoint(model=model).restore(ck).expect_partial()
    print(f"restored {ck}")

opt = keras.optimizers.Adam(pf.LR)
if pf.AMP:
    opt = keras.mixed_precision.LossScaleOptimizer(opt)


def once(n):
    rows = s["tr"].iloc[:n]
    X = pf.inputs_for(s, rows)
    Y = s["label_matrix"](rows.chain.values, s["terms"], s["chain_terms"])
    with tf.GradientTape() as tape:
        p = model(pf.feed([tf.constant(a) for a in X]), training=True)
        loss = tf.reduce_mean(keras.losses.binary_crossentropy(Y, p))
        tgt = opt.get_scaled_loss(loss) if pf.AMP else loss
    g = tape.gradient(tgt, model.trainable_variables)
    return (opt.get_unscaled_gradients(g) if pf.AMP else g), float(loss)


if pf.AMP:                                        # settle the scaler, as preflight does
    for _ in range(3):
        (g, _l), n = pf.with_smaller_batch(lambda k: once(k), "warm-up")
        opt.apply_gradients(zip(g, model.trainable_variables))
(grads, loss), n_used = pf.with_smaller_batch(lambda k: once(k), "gradient")

flat = [tf.cast(g, tf.float32) for g in grads if g is not None]
gl = float(tf.linalg.global_norm(flat))
per = [float(tf.norm(g)) for g in flat]
nz = float(np.mean([float(tf.math.count_nonzero(g)) / float(tf.size(g)) for g in flat]))
dead = sum(1 for v in per if v == 0.0)
print(f"\nmeasured on {n_used} proteins, loss {loss:.5f}")
print(f"global gradient norm        : {gl:.4e}")
print(f"weights with no gradient    : {sum(1 for g in grads if g is None)} of {len(grads)}")
print(f"weights with a zero gradient: {dead} of {len(grads)}")
print(f"non-zero gradient entries   : {nz * 100:.1f} %")
print(f"per-tensor norm, smallest   : {min(per):.3e}   largest: {max(per):.3e}")

before = [v.numpy().copy() for v in model.trainable_variables]
opt.apply_gradients(zip(grads, model.trainable_variables))
moved = [float(np.abs(v.numpy() - b).max()) for v, b in zip(model.trainable_variables, before)]
print(f"tensors that moved on a step: {sum(1 for m in moved if m > 0)} of {len(moved)}, "
      f"largest change {max(moved):.3e}")
print("\nVERDICT: gradients and updates are " +
      ("HEALTHY" if gl > 0 and np.isfinite(gl) and dead == 0 and min(moved) > 0
       else "NOT healthy"))
