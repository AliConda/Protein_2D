"""
plot_training_curves.py  -  training and validation curves for one or more runs
(added 2026-12-18)

Draws, from each run's training_log.csv:
  left   training loss and validation loss against epoch
  middle validation Fmax against epoch, with the best epoch marked
  right  peak GPU memory and minutes an epoch, so a spill into system RAM shows up as a step

Headless: writes a PNG, never opens a window.

  python "code/plot_training_curves.py" voxel3d_cc_group_amp_seed1
  python "code/plot_training_curves.py" voxel3d_cc_group_amp_seed1 cc_nov3d_run1
  python "code/plot_training_curves.py" --out curves.png <run> [<run> ...]

A run is a folder name under results/, or a path. With several, they are drawn on the same axes.
"""
import sys, os
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
RESULTS = ROOT / "results"


def load(name):
    d = Path(name) if Path(name).is_dir() else RESULTS / name
    log = d / "training_log.csv"
    if not log.exists():
        raise SystemExit(f"No training_log.csv in {d}")
    return d.name, pd.read_csv(log)


def main(names, out=None):
    runs = [load(n) for n in names]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (name, t) in enumerate(runs):
        c = colours[i % len(colours)]
        ax[0].plot(t.epoch, t.train_loss, color=c, label=f"{name} train")
        ax[0].plot(t.epoch, t.valid_loss, color=c, linestyle="--", label=f"{name} valid")

        ax[1].plot(t.epoch, t.valid_fmax, color=c, marker=".", label=name)
        b = t.loc[t.valid_fmax.idxmax()]
        ax[1].plot(b.epoch, b.valid_fmax, color=c, marker="*", markersize=16)
        ax[1].annotate(f"{b.valid_fmax:.4f} @ {int(b.epoch)}",
                       (b.epoch, b.valid_fmax), textcoords="offset points",
                       xytext=(4, -14), color=c, fontsize=9)

        if "gpu_peak_MB" in t:
            ax[2].plot(t.epoch, t.gpu_peak_MB / 1000, color=c, label=f"{name} GPU GB")
            spill = t[t.get("spill", 0) == 1]
            if len(spill):
                ax[2].plot(spill.epoch, spill.gpu_peak_MB / 1000, "rx", markersize=10,
                           label=f"{name}: spilled to system RAM")
        ax2 = ax[2].twinx() if i == 0 else ax2
        ax2.plot(t.epoch, t.minutes, color=c, linestyle=":", alpha=0.7)

    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss (solid = train, dashed = valid)")
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="epoch", ylabel="validation Fmax",
              title="Validation Fmax (star = best epoch, the saved model)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    ax[2].set(xlabel="epoch", ylabel="peak GPU memory (GB)",
              title="Resources (solid = GPU GB, dotted = minutes an epoch)")
    ax2.set_ylabel("minutes an epoch")
    ax[2].legend(fontsize=8, loc="lower left")
    fig.tight_layout()

    out = Path(out) if out else RESULTS / f"curves_{'_vs_'.join(n for n, _ in runs)}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"written: {out}")
    for name, t in runs:
        b = t.loc[t.valid_fmax.idxmax()]
        line = (f"{name}: {len(t)} epochs, best valid Fmax {b.valid_fmax:.5f} at epoch "
                f"{int(b.epoch)} (cut-off {b.best_cutoff:.2f}), {t.minutes.mean():.2f} min an epoch")
        if "gpu_peak_MB" in t:
            line += (f", GPU peak {t.gpu_peak_MB.max():,.0f} MB, "
                     f"{int(t.spill.sum()) if 'spill' in t else 0} epochs spilled")
        print(line)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not args:
        print(__doc__)
    else:
        main(args, out)
