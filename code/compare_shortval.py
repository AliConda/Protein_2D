"""Side-by-side comparison of the two short validation runs."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_paths import RESULTS as R
FLOOR_V, FLOOR_T = 0.2495, 0.1899
runs = {"2D, six depth maps (1e-4)": R / "cc_nov3d_run1_group_amp_micro8_lr0.0001_ep10_seed1",
        "3D, 1 A voxel grid (2e-4)": R / "voxel3d_cc_group_amp_lr0.0002_ep10_seed1"}

fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
for (name, folder), c in zip(runs.items(), ["tab:blue", "tab:red"]):
    d = pd.read_csv(folder / "training_log.csv")
    ax[0].plot(d.epoch, d.train_loss, color=c, marker="o", label=f"{name}, training")
    ax[0].plot(d.epoch, d.valid_loss, color=c, marker="s", ls="--", label=f"{name}, validation")
    ax[1].plot(d.epoch, d.valid_fmax, color=c, marker="o", label=name)
    ax[2].plot(d.epoch, d.train_fmax, color=c, marker="o", label=name)
    ax[3].plot(d.epoch, d.pred_diversity, color=c, marker="o", label=name)

ax[0].set(xlabel="epoch", ylabel="loss", title="Training (solid) vs validation (dashed) loss")
ax[1].axhline(FLOOR_V, color="grey", ls=":", lw=1.5)
ax[1].annotate("frequency floor 0.2495", (1, FLOOR_V), fontsize=8, va="bottom", color="grey")
ax[1].set(xlabel="epoch", ylabel="validation Fmax", title="Validation Fmax on 1,298 held-out chains")
ax[2].axhline(FLOOR_T, color="grey", ls=":", lw=1.5)
ax[2].annotate("floor 0.1899", (1, FLOOR_T), fontsize=8, va="bottom", color="grey")
ax[2].set(xlabel="epoch", ylabel="training Fmax", title="Training Fmax on chains it trains on")
ax[3].set(xlabel="epoch", ylabel="spread between proteins", yscale="log",
          title="Does the answer depend on the protein?")
for a in ax:
    a.legend(fontsize=7); a.grid(alpha=0.3)
fig.suptitle("Short validation, 10 epochs each: same split, labels, loss, group normalisation, "
             "mixed precision, batch 32, seed 1; only the learning rate differs", y=1.03)
fig.tight_layout()
out = R / "shortval_2d_vs_3d.png"
fig.savefig(out, dpi=120, bbox_inches="tight")
print("written:", out)

rows = []
for name, folder in runs.items():
    d = pd.read_csv(folder / "training_log.csv")
    fl = FLOOR_V
    rows.append({"run": name, "epochs": len(d),
                 "train_loss_first": d.train_loss.iloc[0], "train_loss_last": d.train_loss.iloc[-1],
                 "valid_loss_last": d.valid_loss.iloc[-1],
                 "best_valid_fmax": d.valid_fmax.max(), "above_floor": d.valid_fmax.max() - fl,
                 "best_train_fmax": d.train_fmax.max(),
                 "spread_first": d.pred_diversity.iloc[0], "spread_last": d.pred_diversity.iloc[-1],
                 "spread_rise": d.pred_diversity.iloc[-1] / d.pred_diversity.min(),
                 "escaped": bool(d.escaped_plateau.any()),
                 "min_per_epoch": d.minutes.mean(), "gpu_peak_MB": d.gpu_peak_MB.max(),
                 "spilled": int(d.spill.sum())})
t = pd.DataFrame(rows)
t.to_csv(R / "shortval_2d_vs_3d.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(t.to_string(index=False))
