"""Gather the five seeded runs into one table with mean and standard deviation."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import pandas as pd, numpy as np

from research_paths import RESULTS as R
FLOOR = 0.2495
rows = []
for seed in (1, 2, 3, 4, 5):
    f = R / f"cc_nov3d_run1_group_amp_micro8_lr0.0001_seed{seed}"
    d = pd.read_csv(f / "training_log.csv")
    best = d.loc[d.valid_fmax.idxmax()]
    rows.append({
        "seed": seed,
        "best_valid_fmax": round(float(d.valid_fmax.max()), 4),
        "above_floor": round(float(d.valid_fmax.max()) - FLOOR, 4),
        "best_epoch": int(best.epoch),
        "epochs_run": len(d),
        "train_loss_at_best": round(float(best.train_loss), 5),
        "valid_loss_at_best": round(float(best.valid_loss), 5),
        "train_fmax_at_best": round(float(best.train_fmax), 4),
        "spread_at_best": round(float(best.pred_diversity), 5),
        "min_per_epoch": round(float(d.minutes.mean()), 2),
        "hours_total": round(float(d.minutes.sum()) / 60, 2),
        "gpu_peak_MB": int(d.gpu_peak_MB.max()),
        "spilled_epochs": int(d.spill.sum()),
        "weights_saved": (f / "best_model.h5").exists(),
    })

t = pd.DataFrame(rows)
t.to_csv(R / "five_seeds_cc.csv", index=False)

num = ["best_valid_fmax", "best_epoch", "epochs_run", "min_per_epoch", "hours_total", "gpu_peak_MB"]
print("Five seeded cell-location runs, six depth maps, group normalisation, mixed precision, "
      "4 x 8 = 32, Adam 1e-4\n")
print(t[["seed", "best_valid_fmax", "above_floor", "best_epoch", "epochs_run",
         "min_per_epoch", "hours_total", "gpu_peak_MB", "spilled_epochs",
         "weights_saved"]].to_string(index=False))
print()
f = t.best_valid_fmax
print(f"validation Fmax : mean {f.mean():.4f}, sd {f.std(ddof=1):.4f} "
      f"(population sd {f.std(ddof=0):.4f}), range {f.min():.4f} to {f.max():.4f}, "
      f"spread {f.max()-f.min():.4f}")
print(f"                  mean is {f.mean()-FLOOR:+.4f} against the {FLOOR} frequency floor")
print(f"best epoch      : mean {t.best_epoch.mean():.1f}, sd {t.best_epoch.std(ddof=1):.1f}")
print(f"epochs run      : mean {t.epochs_run.mean():.1f}, total {t.epochs_run.sum()}")
print(f"minutes an epoch: mean {t.min_per_epoch.mean():.2f}, sd {t.min_per_epoch.std(ddof=1):.2f}")
print(f"hours a seed    : mean {t.hours_total.mean():.2f}, sd {t.hours_total.std(ddof=1):.2f}, "
      f"total {t.hours_total.sum():.2f}")
print(f"training GPU peak: max {t.gpu_peak_MB.max():,} MB, "
      f"mean {t.gpu_peak_MB.mean():,.0f} MB; epochs that spilled: {t.spilled_epochs.sum()}")
print(f"\nwritten: {R / 'five_seeds_cc.csv'}")
