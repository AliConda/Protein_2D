"""figure_experiment2.py - Fig 6: the same model on the grouped split, with sequence
relatedness reduced.

Panel A: the four measured Fmax figures, each beside the frequency baseline of its own
         population, so that only headroom is compared across experiments.
Panel B: the margin over each population's own baseline, which is the quantity the paper
         compares; Experiment 1's test bar is negative.
Panel C: Experiment 2's training and validation Fmax by epoch, seed 1, showing that the runs
         fit the training proteins and fail to transfer.

Every number is transcribed from the recorded outputs and appears in the paper's tables:
  results/cc_test_final/summary.json                                   (Experiment 1)
  results/exp2_cc_designG_group_amp_micro8_lr0.0001_seed*/test_fmax.csv (Experiment 2)
  experiment2_grouped_split/RESULTS_five_seeds.md                      (baselines, curves)
No data file is read, so the figure regenerates from a clean clone.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOS = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "font.family": "Liberation Sans", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6}
C2D = "#4a6fa5"
CBASE = "#b03a2e"

# (label, experiment, set, fmax, sd, baseline)
BARS = [("Exp 1\nvalidation", 0.3358, 0.0058, 0.2495),
        ("Exp 1\ntest",       0.27847, 0.01838, 0.31771),
        ("Exp 2\nvalidation", 0.27988, 0.00460, 0.26205),
        ("Exp 2\ntest",       0.29498, 0.00280, 0.2686)]
# seed 1's training_log.csv, all 18 epochs, verbatim
EP_TRAIN = [0.35796, 0.34367, 0.34511, 0.35550, 0.35947, 0.37222, 0.33887, 0.32838, 0.35457,
            0.39014, 0.37286, 0.41035, 0.40140, 0.42546, 0.43631, 0.46817, 0.45060, 0.48705]
EP_VALID = [0.25795, 0.27171, 0.28162, 0.27491, 0.27757, 0.25920, 0.25881, 0.25552, 0.25810,
            0.23777, 0.25338, 0.25294, 0.25385, 0.24338, 0.24737, 0.23299, 0.24926, 0.22978]


def panel_a(ax):
    x = np.arange(len(BARS))
    ax.bar(x - 0.19, [b[1] for b in BARS], 0.36, color=C2D, label="depth-map model",
           yerr=[b[2] for b in BARS], capsize=2.5, error_kw=dict(lw=0.8))
    ax.bar(x + 0.19, [b[3] for b in BARS], 0.36, color=CBASE,
           label="frequency baseline of that population")
    for xi, b in zip(x, BARS):
        ax.text(xi - 0.19, b[1] + b[2] + 0.006, f"{b[1]:.3f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b[3] + 0.006, f"{b[3]:.3f}", ha="center", fontsize=8, color=CBASE)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in BARS])
    ax.set_ylabel("protein-centric Fmax"); ax.set_ylim(0, 0.50)
    ax.legend(loc="upper center", frameon=False, fontsize=8, handlelength=1.4)
    ax.set_title("A  Each result beside its own baseline", loc="left", fontweight="bold",
                 fontsize=8)


def panel_b(ax):
    x = np.arange(len(BARS))
    m = [b[1] - b[3] for b in BARS]
    ax.bar(x, m, 0.5, color=[C2D if v > 0 else CBASE for v in m],
           yerr=[b[2] for b in BARS], capsize=2.5, error_kw=dict(lw=0.8))
    ax.axhline(0, color="black", lw=0.6)
    for xi, v, b in zip(x, m, BARS):
        off = 0.004 if v > 0 else -0.004
        ax.text(xi, v + b[2] * (1 if v > 0 else -1) + off, f"{v:+.3f}",
                ha="center", va="bottom" if v > 0 else "top", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in BARS])
    ax.set_ylabel("Fmax minus that population's baseline")
    ax.set_ylim(-0.095, 0.115)
    ax.set_title("B  Headroom over that baseline", loc="left", fontweight="bold", fontsize=8)


def panel_c(ax):
    ep = np.arange(1, len(EP_TRAIN) + 1)
    ax.plot(ep, EP_TRAIN, "-o", color=C2D, ms=2.5, lw=1.1, label="training Fmax")
    ax.plot(ep, EP_VALID, "-s", color="#777777", ms=2.5, lw=1.1, label="validation Fmax")
    ax.plot([3], [0.28162], "o", mfc="none", mec="black", ms=7, mew=0.9)
    ax.annotate("best epoch", (3, 0.28162), (5.2, 0.305), fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.axhline(0.26205, color=CBASE, ls="--", lw=0.9, label="validation frequency baseline")
    ax.set_xlabel("epoch"); ax.set_ylabel("protein-centric Fmax")
    ax.set_ylim(0.20, 0.56); ax.legend(loc="upper left", frameon=False)
    ax.set_title("C  Exp 2, seed 1: fits, no transfer", loc="left", fontweight="bold",
                 fontsize=8)


def main(dpi, formats, outdir):
    plt.rcParams.update(PLOS)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8))
    panel_a(axes[0]); panel_b(axes[1]); panel_c(axes[2])
    fig.tight_layout(pad=0.6)
    outdir.mkdir(parents=True, exist_ok=True)
    for f in formats:
        p = outdir / f"Fig6_experiment2.{f}"
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if f == "tiff" else {}
        fig.savefig(p, dpi=dpi, **kw)
        print(f"wrote {p}  {p.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    here = Path(__file__).resolve().parent.parent
    main(int(arg("--dpi", "600")), tuple(arg("--formats", "png,tiff,pdf").split(",")),
         Path(arg("--out", str(here / "figures"))))
