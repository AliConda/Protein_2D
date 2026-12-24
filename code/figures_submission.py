"""figures_submission.py - every remaining figure, at PLOS ONE submission resolution.

Rebuilds Figs 2 and 3 and S1-S6 from the recorded CSVs and training logs, in one style, at
600 dpi, as PNG + TIFF + PDF. Figs 1 and 4 have their own scripts (figure_representation.py,
figure_categories.py) and use the same style block.

Nothing is trained or re-scored here: every number comes from a file written at the time.

    python code/figures_submission.py            # all of them
    python code/figures_submission.py --only 2   # one
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_paths import ROOT, RESULTS, RECORDS, FIGURES
# The recorded results of the paper by default; --results draws your own runs instead.
R = RESULTS if "--results" in sys.argv else RECORDS
OUT = FIGURES

# One style for the whole figure set. PLOS ONE: 7.5 in maximum width, 8 pt text.
PLOS = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "font.family": "sans-serif", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "legend.frameon": False, "savefig.facecolor": "white",
}
C2D, C3D = "#4a6fa5", "#b03a2e"          # the same two colours everywhere: 2D blue, 3D red
GREY, FLOOR = "#8a8a8a", "#2c3e50"
FLOOR_CC = 0.2495


def save(fig, name, dpi=600, formats=("png", "tiff", "pdf")):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        p = OUT / f"{name}.{ext}"
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(p, dpi=dpi, format=ext, **kw)
    plt.close(fig)
    print(f"   {name}: " + ", ".join(
        f"{e} {(OUT / f'{name}.{e}').stat().st_size/1048576:.1f} MB" for e in formats))


def tidy(ax, top_right=True):
    for s in (("top", "right") if top_right else ("top",)):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- Fig 2
def fig2():
    seeds = pd.read_csv(R / "five_seeds_cc.csv")
    cost = json.loads((R / "benchmark_cost.json").read_text())
    fig = plt.figure(figsize=(7.5, 2.9))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.17, top=0.88, wspace=0.42)

        ax = fig.add_subplot(gs[0])
        ax.bar(seeds.seed, seeds.best_valid_fmax, color=C2D, width=0.62)
        ax.axhline(FLOOR_CC, color=FLOOR, lw=0.9, ls="--")
        ax.text(5.45, FLOOR_CC + 0.004, "frequency floor 0.2495", ha="right", fontsize=6.4,
                color=FLOOR)
        m, sd = seeds.best_valid_fmax.mean(), seeds.best_valid_fmax.std(ddof=1)
        ax.axhline(m, color="#222222", lw=0.8)
        ax.text(0.55, m + 0.008, f"mean {m:.4f} $\\pm$ {sd:.4f}", fontsize=6.4)
        ax.set_xticks(seeds.seed); ax.set_xlabel("seed")
        ax.set_ylabel("validation Fmax"); ax.set_ylim(0, 0.42)
        ax.set_title("A   five seeded runs", loc="left", pad=5); tidy(ax)

        ax = fig.add_subplot(gs[1])
        ax.scatter(seeds.best_epoch, seeds.best_valid_fmax, color=C2D, zorder=3)
        for _, r in seeds.iterrows():
            ax.annotate(int(r.seed), (r.best_epoch, r.best_valid_fmax), fontsize=6.2,
                        xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("best epoch"); ax.set_ylabel("validation Fmax")
        ax.set_xlim(10, 52); ax.set_ylim(0.32, 0.35)
        ax.set_title("B   the score is stable, the epoch is not", loc="left", pad=5); tidy(ax)

        ax = fig.add_subplot(gs[2])
        def tr(model, key):
            """Exactly as table 2 reports it: mean epoch time, peak memory as the peak."""
            v = cost["training"][model]
            v = v if isinstance(v, list) else [v]
            vals = [r[key] for r in v]
            return float(max(vals) if "peak" in key else np.mean(vals))

        def inf(model):
            return cost["inference"][model]["by_batch"]["8"]["ms_per_protein"]

        rows = [("epoch\n(min)", tr("2d", "min_per_epoch"), tr("3d", "min_per_epoch")),
                ("train peak\n(GB)", tr("2d", "gpu_peak_MB") / 1024,
                 tr("3d", "gpu_peak_MB") / 1024),
                ("inference\n(ms/protein)", inf("2d"), inf("3d"))]
        y = np.arange(len(rows)); h = 0.34
        ax.barh(y + h / 2, [r[1] for r in rows], h, color=C2D, label="six depth maps")
        ax.barh(y - h / 2, [r[2] for r in rows], h, color=C3D, label="1 $\\AA$ voxel grid")
        for i, r in enumerate(rows):
            ax.text(r[2] * 1.15, i - h / 2, f"{r[2]/r[1]:.1f}$\\times$", va="center", fontsize=6.4)
        ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
        ax.set_xlim(0.8, 420)
        ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.02))
        ax.set_title("C   cost, same card, log scale", loc="left", pad=5)
        ax.tick_params(axis="y", length=0); tidy(ax)
    save(fig, "Fig2_seeds_and_cost")


# ---------------------------------------------------------------- Fig 3
def fig3():
    n1000 = pd.read_csv(R / "voxel3d_cc_group_amp_lr0.0005_ep100_warm350_n1000_seed1"
                        / "training_log.csv")
    fig = plt.figure(figsize=(7.5, 2.9))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.17, top=0.88, wspace=0.38)

        ax = fig.add_subplot(gs[0])
        ax.plot(n1000.epoch, n1000.train_loss, color=C3D, label="training")
        ax.plot(n1000.epoch, n1000.valid_loss, color=C3D, ls="--", label="validation")
        ax.axhline(0.0620, color=FLOOR, lw=0.9, ls=":")
        ax.text(52, 0.115, "threshold registered before the run: 0.0620", ha="center",
                fontsize=6.2, color=FLOOR)
        ax.annotate("", xy=(52, 0.0625), xytext=(52, 0.108),
                    arrowprops=dict(arrowstyle="->", lw=0.5, color=FLOOR))
        ax.set_xlabel("epoch"); ax.set_ylabel("loss")
        ax.set_title("A   loss falls, and stops short", loc="left", pad=5)
        ax.legend(loc="upper right"); tidy(ax)

        ax = fig.add_subplot(gs[1])
        ax.plot(n1000.epoch, n1000.train_fmax, color=C3D, label="training")
        ax.plot(n1000.epoch, n1000.valid_fmax, color=C3D, ls="--", label="validation")
        ax.axhline(0.3408, color=FLOOR, lw=0.9, ls=":")
        ax.text(100, 0.345, "threshold 0.3408", ha="right", fontsize=6.2, color=FLOOR)
        ax.axhline(0.2408, color=GREY, lw=0.9, ls="--")
        ax.text(28, 0.178, "this subset's floor 0.2408", ha="center", fontsize=6.2, color=GREY)
        ax.annotate("", xy=(28, 0.2385), xytext=(28, 0.186),
                    arrowprops=dict(arrowstyle="->", lw=0.5, color=GREY))
        ax.set_xlabel("epoch"); ax.set_ylabel("Fmax"); ax.set_ylim(0.15, 0.40)
        ax.set_title("B   never leaves the base rate", loc="left", pad=5)
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86)); tidy(ax)

        ax = fig.add_subplot(gs[2])
        ax.semilogy(n1000.epoch, n1000.pred_diversity, color=C3D)
        ax.axhline(0.005, color=FLOOR, lw=0.9, ls=":")
        ax.text(100, 0.0056, "threshold 0.005", ha="right", fontsize=6.2, color=FLOOR)
        ax.axhline(0.0324, color=C2D, lw=0.9)
        ax.text(52, 0.0205, "depth maps at their best epoch, 0.0324", ha="center",
                fontsize=6.2, color=C2D)
        ax.set_xlabel("epoch"); ax.set_ylabel("spread between proteins")
        ax.set_title("C   the diagnostic that matters", loc="left", pad=5); tidy(ax)
    save(fig, "Fig3_3d_control")


# ---------------------------------------------------------------- S1
def s1():
    sw = pd.read_csv(R / "sweep_lr_100_u600.csv")
    fig = plt.figure(figsize=(7.5, 2.7))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, bottom=0.19, top=0.87, wspace=0.28)
        ax = fig.add_subplot(gs[0])
        for model, c, mk in (("2d", C2D, "o"), ("3d", C3D, "s")):
            d = sw[sw.model == model].sort_values("lr")
            ax.semilogx(d.lr, d.best_train_fmax, marker=mk, color=c,
                        label="six depth maps" if model == "2d" else "1 $\\AA$ voxel grid")
        ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
        ax.set_xlabel("learning rate"); ax.set_ylabel("best training Fmax, 100 proteins")
        ax.set_ylim(0, 1.08); ax.legend(loc="center left")
        ax.set_title("A   600 updates, 100 proteins", loc="left", pad=5); tidy(ax)

        ax = fig.add_subplot(gs[1])
        for model, c, mk in (("2d", C2D, "o"), ("3d", C3D, "s")):
            d = sw[sw.model == model].sort_values("lr")
            ax.loglog(d.lr, d.final_loss, marker=mk, color=c)
        ax.set_xlabel("learning rate"); ax.set_ylabel("final training loss")
        ax.set_title("B   the same runs, by loss", loc="left", pad=5); tidy(ax)
    save(fig, "S1_Fig_lr_sweeps")


# ---------------------------------------------------------------- S2
def s2():
    d = pd.read_csv(R / "overfit_2d_vs_3d_cc_8_group_amp_lr0.0001_both.csv")
    fig = plt.figure(figsize=(7.5, 2.7))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.19, top=0.87, wspace=0.34)
        for k, (col, lab, logy) in enumerate((("loss", "training loss", True),
                                              ("train_fmax", "training Fmax", False),
                                              ("pred_spread_between_proteins",
                                               "spread between proteins", True))):
            ax = fig.add_subplot(gs[k])
            for model, c in (("2d", C2D), ("3d", C3D)):
                s = d[d.model == model]
                (ax.semilogy if logy else ax.plot)(s["update"], s[col], color=c,
                                                   label="six depth maps" if model == "2d"
                                                   else "1 $\\AA$ voxel grid")
            ax.set_xlabel("update"); ax.set_ylabel(lab)
            ax.set_title("ABC"[k] + "   " + ("loss", "Fmax", "prediction spread")[k],
                         loc="left", pad=5)
            if k == 1:
                ax.legend(loc="lower right")
            tidy(ax)
        fig.text(0.5, 0.005, "eight proteins, identical for both models", ha="center",
                 fontsize=6.4, color="#333333")
    save(fig, "S2_Fig_overfit_8_proteins")


# ---------------------------------------------------------------- S3
def s3():
    runs = [("six depth maps, 1e-4", C2D,
             "cc_nov3d_run1_group_amp_micro8_lr0.0001_ep10_seed1"),
            ("1 $\\AA$ voxels, 2e-4", C3D, "voxel3d_cc_group_amp_lr0.0002_ep10_seed1")]
    fig = plt.figure(figsize=(7.5, 2.7))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.19, top=0.87, wspace=0.36)
        for k, (col, lab, extra) in enumerate((("valid_fmax", "validation Fmax", FLOOR_CC),
                                               ("train_loss", "training loss", None),
                                               ("pred_diversity", "spread between proteins",
                                                None))):
            ax = fig.add_subplot(gs[k])
            for lab2, c, folder in runs:
                d = pd.read_csv(R / folder / "training_log.csv")
                ax.plot(d.epoch, d[col], color=c, label=lab2)
            if extra:
                ax.axhline(extra, color=FLOOR, lw=0.9, ls="--")
                ax.text(10, extra - 0.013, "floor 0.2495", ha="right", fontsize=6.2, color=FLOOR)
            if col == "pred_diversity":
                ax.set_yscale("log")
            ax.set_xlabel("epoch"); ax.set_ylabel(lab)
            ax.set_title("ABC"[k] + "   " + ("validation Fmax", "training loss",
                                             "prediction spread")[k], loc="left", pad=5)
            if k == 0:
                ax.legend(loc="lower right")
            tidy(ax)
    save(fig, "S3_Fig_short_validation")


# ---------------------------------------------------------------- S4 and S5
def _curves(folder, name, title, thresholds=None):
    d = pd.read_csv(R / folder / "training_log.csv")
    has = lambda c: c in d.columns
    fig = plt.figure(figsize=(7.5, 2.7))
    with plt.rc_context(PLOS):
        n = 3 if has("pred_diversity") else 2
        gs = fig.add_gridspec(1, n, left=0.075, right=0.985, bottom=0.19, top=0.84, wspace=0.36)
        ax = fig.add_subplot(gs[0])
        ax.plot(d.epoch, d.train_loss, color=C3D, label="training")
        ax.plot(d.epoch, d.valid_loss, color=C3D, ls="--", label="validation")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(); tidy(ax)
        ax.set_title("A   loss", loc="left", pad=5)
        ax = fig.add_subplot(gs[1])
        ax.plot(d.epoch, d.valid_fmax, color=C3D, ls="--", label="validation")
        if has("train_fmax"):
            ax.plot(d.epoch, d.train_fmax, color=C3D, label="training")
        ax.axhline(FLOOR_CC, color=FLOOR, lw=0.9, ls="--")
        ax.text(d.epoch.max(), FLOOR_CC + 0.002, "floor 0.2495", ha="right", fontsize=6.2,
                color=FLOOR)
        if thresholds:
            ax.axhline(thresholds, color=FLOOR, lw=0.9, ls=":")
            ax.text(d.epoch.max(), thresholds + 0.002, f"threshold {thresholds}", ha="right",
                    fontsize=6.2, color=FLOOR)
        ax.set_xlabel("epoch"); ax.set_ylabel("Fmax")
        ax.legend(loc="lower left"); tidy(ax)
        ax.set_title("B   Fmax", loc="left", pad=5)
        if n == 3:
            ax = fig.add_subplot(gs[2])
            ax.semilogy(d.epoch, d.pred_diversity, color=C3D)
            ax.axhline(0.005, color=FLOOR, lw=0.9, ls=":")
            ax.text(d.epoch.max(), 0.0054, "threshold 0.005", ha="right", fontsize=6.2,
                    color=FLOOR)
            ax.set_xlabel("epoch"); ax.set_ylabel("spread between proteins"); tidy(ax)
            ax.set_title("C   prediction spread", loc="left", pad=5)
        for ax in fig.axes:
            if d.epoch.max() <= 12:
                ax.set_xticks(range(1, int(d.epoch.max()) + 1, 2))
        fig.suptitle(title, x=0.075, ha="left", fontsize=8.5)
    save(fig, name)


# ---------------------------------------------------------------- S6
def s6():
    import numpy as np
    chunks = sorted((ROOT / "data" / "voxels_192" / "chunks").glob("train_*.npz"))
    if not chunks:
        print("   S6 skipped: no voxel chunks found")
        return
    import pandas as pd
    meta = chunks[0].with_suffix(".csv")
    chain = pd.read_csv(meta).chain.iloc[0] if meta.exists() else "one training chain"
    with np.load(chunks[0]) as z:
        key = [k for k in z.files if not k.endswith("_meta")][0]
        arr = z[key]
    g = arr[0] if arr.ndim == 2 else arr          # one chain
    if g.size * 8 == 192 ** 3:                    # stored as bits
        g = np.unpackbits(g)
    g = g.reshape(192, 192, 192).astype(np.uint8)
    fig = plt.figure(figsize=(7.5, 2.7))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 3, left=0.04, right=0.99, bottom=0.08, top=0.86, wspace=0.12)
        for k, (axis, lab) in enumerate(((0, "looking along x"), (1, "along y"), (2, "along z"))):
            ax = fig.add_subplot(gs[k])
            ax.imshow(g.sum(axis=axis).T, origin="lower", cmap="Greys")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{'ABC'[k]}   {lab}", loc="left", pad=4)
        fig.text(0.5, 0.02, f"chain {chain}: summed occupancy of the 192$^3$ grid, "
                            f"{int(g.sum()):,} filled voxels ({100*g.mean():.3f}% of the box)",
                 ha="center", fontsize=6.4, color="#333333")
    save(fig, "S6_Fig_voxel_grid")


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    jobs = {
        "2": fig2, "3": fig3, "S1": s1, "S2": s2, "S3": s3,
        "S4": lambda: _curves("voxel3d_cc_group_amp_lr0.0005_ep10_warm350_seed1",
                              "S4_Fig_escape_attempt",
                              "The escape attempt: 1 $\\AA$ voxels at 5e-4 with 350 updates of "
                              "warm-up, 11,300 chains", thresholds=0.2695),
        "S5": lambda: _curves("voxel3d_cc_group_amp_seed1", "S5_Fig_voided_pilot",
                              "The voided pilot run: the learning rate was carried over "
                              "unchanged from the batch-normalised model"),
        "S6": s6,
    }
    for k, fn in jobs.items():
        if only and k != only:
            continue
        print(f"{k}:")
        try:
            fn()
        except Exception as e:                 # a missing log must not stop the rest
            print(f"   FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
