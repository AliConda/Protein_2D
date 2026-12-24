"""figure_test_result.py - Fig 5: the held-out result against its baseline, and why the
baseline is not a constant.

Every number here is transcribed from the recorded outputs and is listed in the paper's tables:
  results/cc_test_final/summary.json          (test seeds, subsets, baselines)
  results/cc_test_final_DRYRUN/summary.json   (validation rehearsal)
  tables/table9_baseline_vs_density.csv    (the validation density partition)
No data file is read, so the figure can be regenerated anywhere, including from the public
repository, without the 1.7 GB of experimental outputs.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOS = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6}
C2D = "#4a6fa5"      # the depth-map model, as in every other figure
CBASE = "#b03a2e"    # baselines, as the voxel control is drawn elsewhere

VALID = dict(fmax=0.3358, sd=0.0058, base=0.2495, seeds=[0.3291,0.3443,0.3334,0.3337,0.3383])
TEST = dict(fmax=0.27847, sd=0.01838, base=0.31771,
            seeds=[0.28259,0.27516,0.24863,0.29541,0.29055])
SUBSETS = [("<30%",1717,0.24981,0.02252), ("<40%",1937,0.25058,0.02240),
           ("<50%",2199,0.25535,0.02093), ("<70%",2733,0.26416,0.01900),
           ("<95%\n(all)",3415,0.27847,0.01838)]
DENSITY = [("1-3",718,1.87,0.2222,0.3121), ("4-7",271,5.17,0.2117,0.3328),
           ("8+",309,13.00,0.3012,0.3573), ("10+",210,15.03,0.3062,0.3296),
           ("12+",150,16.87,0.3221,0.3507)]


def panel_a(ax):
    x = [0, 1]
    ax.bar(x, [VALID["fmax"], TEST["fmax"]], 0.5, color=C2D,
           yerr=[VALID["sd"], TEST["sd"]], capsize=3, error_kw=dict(lw=0.8))
    for xi, d in zip(x, (VALID, TEST)):
        ax.hlines(d["base"], xi - 0.3, xi + 0.3, color=CBASE, lw=1.6, zorder=5)
        ax.scatter([xi] * 5, d["seeds"], s=7, color="0.15", zorder=6, clip_on=False)
    ax.hlines([], [], [], color=CBASE)  # keep legend handles tidy
    ax.set_xticks(x)
    ax.set_xticklabels([f"validation\n1,298 chains\n5.21 labels each",
                        f"test\n3,415 chains\n11.71 labels each"])
    ax.set_ylabel("protein-centric Fmax")
    ax.set_ylim(0.20, 0.38)
    ax.annotate("+0.086", (0, 0.3358), textcoords="offset points", xytext=(26, -2),
                fontsize=7, color=C2D)
    ax.annotate("-0.039", (1, 0.27847), textcoords="offset points", xytext=(26, 6),
                fontsize=7, color=CBASE)
    ax.set_title("A  Model against the frequency baseline\n     measured on the same chains",
                 loc="left")
    ax.legend([plt.Line2D([], [], color=CBASE, lw=1.6),
               plt.Line2D([], [], marker="o", color="0.15", lw=0, ms=3)],
              ["frequency baseline", "individual seeds"], loc="upper right", frameon=False)


def panel_b(ax):
    x = np.arange(len(SUBSETS))
    ax.bar(x, [s[2] for s in SUBSETS], 0.6, color=C2D,
           yerr=[s[3] for s in SUBSETS], capsize=3, error_kw=dict(lw=0.8))
    ax.axhline(TEST["base"], color=CBASE, lw=1.2, ls="--")
    ax.text(len(SUBSETS) - 0.5, TEST["base"] + 0.004, "frequency baseline, full test set 0.3177",
            fontsize=6.5, color=CBASE, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s[0]}\nn={s[1]:,}" for s in SUBSETS])
    ax.set_ylabel("test Fmax")
    ax.set_ylim(0.20, 0.35)
    ax.set_xlabel("maximum sequence identity to any training chain")
    ax.set_title("B  All identity subsets, reported as the protocol required", loc="left")


def panel_c(ax):
    # The first three groups are disjoint and are joined by a line; the last two are nested
    # subsets of the third and are drawn as open markers, not as further points on a sequence.
    x = np.arange(len(DENSITY))
    d3, dn = DENSITY[:3], DENSITY[3:]
    ax.plot(x[:3], [d[3] for d in d3], "o-", color=CBASE, lw=1.2, ms=4,
            label="frequency baseline")
    ax.plot(x[:3], [d[4] for d in d3], "s-", color=C2D, lw=1.2, ms=4,
            label="depth-map model, five seeds")
    ax.plot(x[3:], [d[3] for d in dn], "o", mfc="none", color=CBASE, ms=4, lw=0)
    ax.plot(x[3:], [d[4] for d in dn], "s", mfc="none", color=C2D, ms=4, lw=0)
    ax.axvline(2.5, color="0.8", lw=0.6, ls=":")
    ax.text(3.5, 0.3875, "nested subsets of \"8 or more\"", fontsize=6.5, color="0.4",
            ha="center")
    for xi, d in zip(x, DENSITY):
        ax.annotate(f"+{d[4]-d[3]:.3f}", (xi, d[4]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=6.5, color="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d[0]}\nn={d[1]}\n{d[2]:.1f} labels" for d in DENSITY])
    ax.set_xlabel("validation chains grouped by number of cellular-component labels")
    ax.set_ylabel("Fmax")
    ax.set_ylim(0.18, 0.40)
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(0.99, 0.03))
    ax.set_title("C  Within validation alone, the baseline rises with annotation density\n"
                 "     while the model does not", loc="left")


def main(dpi=600, formats=("png", "tiff", "pdf"), out=Path(".")):
    plt.rcParams.update(PLOS)
    fig = plt.figure(figsize=(7.5, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.28)
    panel_a(fig.add_subplot(gs[0, 0]))
    panel_b(fig.add_subplot(gs[0, 1]))
    panel_c(fig.add_subplot(gs[1, :]))
    for ax in fig.get_axes():
        ax.spines[["top", "right"]].set_visible(False)
    out.mkdir(parents=True, exist_ok=True)
    for f in formats:
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if f == "tiff" else {}
        path = out / f"Fig5_test_result.{f}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", **kw)
        print("wrote", path, f"{path.stat().st_size/1e6:.2f} MB")
    plt.close(fig)


if __name__ == "__main__":
    a = sys.argv[1:]
    dpi = int(a[a.index("--dpi") + 1]) if "--dpi" in a else 600
    out = Path(a[a.index("--out") + 1]) if "--out" in a else Path(__file__).resolve().parent.parent / "figures"
    main(dpi=dpi, out=out)
