"""
overfit_2d_vs_3d.py  -  can each model memorise the SAME small set of proteins?
(asked for by the author, 2026-12-19)

The 3D voxel pilot sat on the frequency floor (validation Fmax 0.2547 against a floor of 0.2495)
with its training loss stalled from about epoch 5. Before spending days on five seeds we need to
know whether that is the 3D representation being genuinely poor, or the 3D code being broken.

A model with no bug in it can memorise a hundred proteins. It should drive the training loss
towards zero and the training Fmax towards 1 on a set that small, while being useless on anything
else - that is the point of the test, not a side effect.

Running the 2D model through exactly the same test is what makes the answer interpretable:

  * both models fit the 100  -> no bug anywhere; the 3D pilot result is about capacity,
                                learning rate or epochs
  * neither fits the 100     -> the fault is in the code both share (labels, loss, Fmax,
                                accumulation, optimiser), not in the 3D model
  * only the 2D fits the 100 -> the fault is specific to the 3D model or its input

Everything is held identical between the two: the same 100 chains in the same order, the same
label matrix, the same loss, optimiser, learning rate, effective batch, normalisation and
precision, and the same number of weight updates. The only differences are the representation
(six 192x192 depth maps against one 192^3 occupancy grid) and the network that consumes it
(three 2D ResNet-18s against one 3D ResNet-18) - which is the comparison the paper is about.

Headless; writes a CSV and a PNG into results/.

  python "code/overfit_2d_vs_3d.py" --cc1 --n 100 --updates 300
  python "code/overfit_2d_vs_3d.py" --cc1 --n 100 --only 3d
  Options: --norm group|batch (default group, as the pilot ran), --amp, --lr 1e-3,
           --micro 8 (3D micro-batch; the 2D model takes the whole 32 at once unless
           --match-micro is given, which makes it accumulate the same way)
"""
import sys, os, time, json
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runstatus

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
RESULTS = ROOT / "results"


def arg(name, default=None, cast=str):
    a = sys.argv[1:]
    return cast(a[a.index(name) + 1]) if name in a else default


N_CHAINS = arg("--n", 100, int)
UPDATES = arg("--updates", 300, int)
NORM = arg("--norm", "group")
LR = arg("--lr", 1e-3, float)
MICRO_3D = arg("--micro", 8, int)
EFFECTIVE = 32
AMP = "--amp" in sys.argv[1:]
MATCH_MICRO = "--match-micro" in sys.argv[1:]
ONLY = arg("--only", None)
TASK = "cc" if "--cc1" in sys.argv[1:] else "mf"


def windows(n, size, rng):
    """Index windows covering all n examples, shuffled, wrapping the last one so nothing is
    left out (100 proteins and a batch of 32 would otherwise drop four of them)."""
    order = rng.permutation(n)
    # With fewer examples than one batch (a deliberately tiny overfit set), the order has to be
    # repeated until a full batch can be cut from it, or the last micro-batches come out empty
    # and the model is handed a zero-length input.
    while len(order) < size:
        order = np.concatenate([order, rng.permutation(n)])
    out = []
    for s in range(0, len(order), size):
        w = order[s:s + size]
        if len(w) < size:                        # wrap to fill the last window
            w = np.concatenate([w, order[:size - len(w)]])
        out.append(w)
    return out


def run(kind, chains_rows, Y, log):
    """One model's overfit attempt. kind is '2d' or '3d'."""
    import tensorflow as tf
    from tensorflow import keras
    import mf_train_nov3d as two_d
    import train_voxel_3d as v3
    from accum import make_accum_step
    from mf_train_nov3d import fmax

    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("mixed_float16" if AMP else "float32")

    two_d.NORM = v3.NORM = NORM
    two_d.N_TERMS = v3.N_TERMS = Y.shape[1]

    t0 = time.time()
    if kind == "3d":
        v3.MICRO = MICRO_3D
        v3.ACCUM = max(1, EFFECTIVE // MICRO_3D)
        X = v3.load_grids(chains_rows)
        model = v3.build_model()
        micro, accum = MICRO_3D, v3.ACCUM
        def feed(w):
            return [tf.constant(X[w])]
        x_for = feed
    else:
        maps = two_d.load_maps(chains_rows)
        model = two_d.build_model()
        micro = MICRO_3D if MATCH_MICRO else EFFECTIVE
        accum = max(1, EFFECTIVE // micro)
        def feed(w):
            return [tf.constant(a) for a in two_d.to_inputs(maps[w])]
        x_for = feed
    load_s = time.time() - t0

    opt = keras.optimizers.Adam(LR)
    if AMP:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    step = make_accum_step(model, opt, keras.losses.binary_crossentropy, accum)

    print(f"\n--- {kind.upper()} model: {model.count_params():,} weights, "
          f"{accum} x {micro} = {accum * micro} a update, {NORM} normalisation, "
          f"{'mixed' if AMP else 'float32'} precision, learning rate {LR:.0e}. "
          f"Input loaded in {load_s:.0f} s. ---")

    def scores():
        out = []
        for i in range(0, len(Y), micro):
            w = np.arange(i, min(i + micro, len(Y)))
            xb = feed(w)
            out.append(model.predict_on_batch(xb[0] if len(xb) == 1 else xb))
        return np.concatenate(out).astype(np.float32)

    def grad_signals():
        """Norm of the gradient that was actually applied on the last update, plus the share of
        gradient entries that are non-zero. Read from the accumulator inside the step, so it costs
        no extra memory and is the same gradient the optimiser used."""
        n = float(step.applied_grad_norm.numpy())
        nz = float(np.mean([float(tf.math.count_nonzero(a)) / float(tf.size(a))
                            for a in step.accumulators]))
        return n, nz

    w_ref = [v.numpy().copy() for v in model.trainable_variables]      # weights at the start
    w_prev = [w.copy() for w in w_ref]

    rng = np.random.default_rng(0)
    t0, u = time.time(), 0
    report_every = max(1, UPDATES // 15)
    while u < UPDATES:
        for w in windows(len(Y), EFFECTIVE, rng):
            if u >= UPDATES:
                break
            u += 1
            ls = []
            for k in range(accum):
                mw = w[k * micro:(k + 1) * micro]
                x = feed(mw)
                ls.append(float(step(x[0] if len(x) == 1 else x, tf.constant(Y[mw]),
                                     k == 0, k == accum - 1)))
            if u % report_every == 0 or u == 1:
                P = scores()
                f, cut = fmax(Y, P)
                gnorm, gnonzero = grad_signals()
                now_w = [v.numpy() for v in model.trainable_variables]
                step_move = float(np.sqrt(sum(float(np.sum((a - b) ** 2))
                                              for a, b in zip(now_w, w_prev))))
                total_move = float(np.sqrt(sum(float(np.sum((a - b) ** 2))
                                               for a, b in zip(now_w, w_ref))))
                frozen = sum(1 for a, b in zip(now_w, w_ref) if np.array_equal(a, b))
                w_prev = [a.copy() for a in now_w]
                row = {"model": kind, "update": u, "loss": round(float(np.mean(ls)), 6),
                       "train_fmax": round(f, 5), "cutoff": cut,
                       "pred_min": round(float(P.min()), 5), "pred_max": round(float(P.max()), 5),
                       "pred_spread_between_proteins": round(float(P.std(0).mean()), 6),
                       "grad_norm": round(gnorm, 6),
                       "grad_nonzero_frac": round(gnonzero, 4),
                       "weight_move_since_last": round(step_move, 6),
                       "weight_move_total": round(total_move, 6),
                       "frozen_tensors": frozen,
                       "minutes": round((time.time() - t0) / 60, 2)}
                log.append(row)
                runstatus.write(RESULTS / f"overfit_{kind}", script="overfit_2d_vs_3d.py",
                                model=kind, stage=f"stage 6: overfit {len(Y)} proteins",
                                epoch=u, total_epochs=UPDATES, seed=0, lr=LR, norm=NORM,
                                amp=AMP, micro=micro, accum=accum, effective_batch=EFFECTIVE,
                                task=TASK, train_chains=len(Y), valid_chains=0,
                                train_loss=row["loss"], train_fmax=row["train_fmax"],
                                pred_diversity=row["pred_spread_between_proteins"],
                                min_per_epoch=round(row["minutes"] / max(u, 1), 4),
                                est_minutes_left=round(row["minutes"] / max(u, 1) * (UPDATES - u), 1),
                                message=("memorising as it should" if f > 0.9 else
                                         "not fitting the set yet"),
                                level="info" if f > 0.9 else "warning")
                print(f"  update {u:4d}: loss {row['loss']:.5f}, grad {gnorm:.3e}, "
                      f"moved {total_move:.3f} (frozen {frozen}), train Fmax {f:.4f} "
                      f"(cut-off {cut:.2f}), scores {P.min():.3f}-{P.max():.3f}, "
                      f"between-protein spread {row['pred_spread_between_proteins']:.5f}, "
                      f"{row['minutes']:.1f} min")

    # Keep the trained weights of every sweep point, so a result can be re-examined without
    # re-running it. One file per model per learning rate; nothing is ever overwritten.
    ckpt = RESULTS / "overfit_checkpoints" / f"{kind}_{TASK}_{N_CHAINS}_{NORM}" \
                     f"{'_amp' if AMP else ''}_lr{LR:g}"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt))
    print(f"  weights saved to {ckpt}.*")
    return log


def main():
    import mf_train_nov3d as two_d
    import train_voxel_3d as v3
    from mf_train_nov3d import read_mf_labels, label_matrix, labelled

    two_d.TASK = TASK
    v3.select_run("cc1" if TASK == "cc" else "mf")
    terms, chain_terms = read_mf_labels(TASK)

    # the same chains for both, taken from the voxel index and checked against the depth index
    vi = v3.read_index()
    tr = vi[vi.split == "train"].reset_index(drop=True)
    tr = tr[labelled(tr.chain.values, chain_terms)].reset_index(drop=True)
    pick = tr.iloc[:N_CHAINS].reset_index(drop=True)
    di = pd.read_csv(ROOT / "data" / "depth_maps_192" / "index.csv")
    di = di[di.status == "ok"].reset_index(drop=True)
    dpick = di[di.chain.isin(pick.chain)].set_index("chain").loc[pick.chain].reset_index()
    assert (dpick.chain.values == pick.chain.values).all(), "chain order differs between the two sets"
    Y = label_matrix(pick.chain.values, terms, chain_terms)

    print(f"Overfit test: {len(pick)} training chains, identical for both models.")
    print(f"  {Y.sum(1).mean():.2f} labels a chain, "
          f"{int((Y.sum(0) > 0).sum())} of {Y.shape[1]} terms represented, "
          f"every chain has at least one label: {bool((Y.sum(1) > 0).all())}")
    print(f"  first five: {', '.join(pick.chain.head().tolist())}")
    print(f"  {UPDATES} weight updates each, which is {UPDATES * EFFECTIVE / len(pick):.0f} "
          f"passes over the set.")
    print("A model with no bug should drive the loss towards zero and the training Fmax towards 1.")

    log = []
    if ONLY in (None, "2d"):
        run("2d", dpick, Y, log)
    if ONLY in (None, "3d"):
        run("3d", pick, Y, log)

    df = pd.DataFrame(log)
    # The learning rate and which models ran must be in the name, or a sweep silently
    # overwrites its own earlier points (which happened on 2026-12-19).
    tag = (f"{TASK}_{N_CHAINS}_{NORM}{'_amp' if AMP else ''}_lr{LR:g}_u{UPDATES}"
           f"{'_' + ONLY if ONLY else '_both'}")
    csv = RESULTS / f"overfit_2d_vs_3d_{tag}.csv"
    df.to_csv(csv, index=False)
    print(f"\nSaved {csv}")

    print(f"\n{'model':>6} {'loss at start':>14} {'loss at end':>12} "
          f"{'Fmax at start':>14} {'Fmax at end':>12} {'verdict':>22}")
    for k in df.model.unique():
        d = df[df.model == k]
        f_end = d.train_fmax.iloc[-1]
        v = ("MEMORISED the set" if f_end > 0.9 else
             "learning, but slowly" if f_end > 0.5 else
             f"CANNOT fit {N_CHAINS} proteins")
        print(f"{k:>6} {d.loss.iloc[0]:14.5f} {d.loss.iloc[-1]:12.5f} "
              f"{d.train_fmax.iloc[0]:14.4f} {d.train_fmax.iloc[-1]:12.4f} {v:>22}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
        for k, c in zip(df.model.unique(), ["tab:blue", "tab:red"]):
            d = df[df.model == k]
            ax[0].plot(d["update"], d.loss, color=c, marker=".", label=f"{k.upper()}")
            ax[1].plot(d["update"], d.train_fmax, color=c, marker=".", label=f"{k.upper()}")
            ax[2].plot(d["update"], d.pred_spread_between_proteins, color=c, marker=".",
                       label=f"{k.upper()}")
        ax[0].set(xlabel="weight updates", ylabel="training loss",
                  title=f"Loss on the same {N_CHAINS} proteins", yscale="log")
        ax[1].axhline(0.9, color="grey", ls="--", lw=1)
        ax[1].set(xlabel="weight updates", ylabel="training Fmax",
                  title="Fmax on the proteins it is training on")
        ax[2].set(xlabel="weight updates", ylabel="spread of scores between proteins",
                  title="Does the answer depend on which protein?", yscale="log")
        for a in ax:
            a.legend(); a.grid(alpha=0.3)
        fig.tight_layout()
        png = RESULTS / f"overfit_2d_vs_3d_{tag}.png"
        fig.savefig(png, dpi=120)
        plt.close(fig)
        print(f"Saved {png}")
    except ImportError:
        pass


if __name__ == "__main__":
    if "--help" in sys.argv[1:] or len(sys.argv) == 1:
        print(__doc__)
    else:
        main()
