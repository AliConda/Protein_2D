"""Collect the learning-rate sweep points into one table and one figure.

Reads every results/overfit_2d_vs_3d_*_u<updates>_<model>.csv, so it works on whatever points
exist; nothing here re-runs or changes a training result.
"""
import os, re, sys
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_paths import RESULTS
PAT = re.compile(r"overfit_2d_vs_3d_(?P<task>\w+?)_(?P<n>\d+)_(?P<norm>\w+?)"
                 r"(?P<amp>_amp)?_lr(?P<lr>[0-9.e+-]+)_u(?P<u>\d+)_(?P<model>2d|3d)\.csv$")


def collect(n_chains, updates):
    rows, curves = [], {}
    for f in sorted(RESULTS.glob("overfit_2d_vs_3d_*.csv")):
        m = PAT.search(f.name)
        if not m or int(m["n"]) != n_chains or int(m["u"]) != updates:
            continue
        d = pd.read_csv(f)
        if d.empty:
            continue
        lr, model = float(m["lr"]), m["model"]
        hit = d[d.train_fmax >= 0.999]["update"]
        half = d[d.train_fmax >= 0.5]["update"]
        tail = d.tail(4)
        rows.append({
            "model": model, "lr": lr, "updates": int(d["update"].iloc[-1]),
            "final_loss": d.loss.iloc[-1], "final_train_fmax": d.train_fmax.iloc[-1],
            "best_train_fmax": d.train_fmax.max(),
            "updates_to_fmax_0.5": int(half.min()) if len(half) else None,
            "updates_to_fmax_1.0": int(hit.min()) if len(hit) else None,
            "lowest_spread": d.pred_spread_between_proteins.min(),
            "final_spread": d.pred_spread_between_proteins.iloc[-1],
            # a point whose Fmax is still rising over its last four readings has not converged
            "still_improving": bool(tail.train_fmax.iloc[-1] > tail.train_fmax.iloc[0]),
            "grad_norm_median": d.grad_norm.median(),
            "weights_moved": d.weight_move_total.iloc[-1],
            "minutes": d.minutes.iloc[-1],
        })
        curves[(model, lr)] = d
    return pd.DataFrame(rows).sort_values(["model", "lr"]), curves


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    u = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    tab, curves = collect(n, u)
    if tab.empty:
        print(f"no sweep points found for {n} proteins at {u} updates")
        return
    out = RESULTS / f"sweep_lr_{n}_u{u}.csv"
    tab.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab.to_string(index=False))
    print(f"\nSaved {out}")

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for r, model in enumerate(["2d", "3d"]):
        pts = sorted(lr for (m, lr) in curves if m == model)
        for lr in pts:
            d = curves[(model, lr)]
            lab = f"{lr:.0e}"
            ax[r][0].plot(d["update"], d.loss, marker=".", label=lab)
            ax[r][1].plot(d["update"], d.train_fmax, marker=".", label=lab)
            ax[r][2].plot(d["update"], d.pred_spread_between_proteins, marker=".", label=lab)
        name = "2D, six depth maps" if model == "2d" else "3D, 1 A voxel grid"
        ax[r][0].set(xlabel="weight updates", ylabel="training loss", yscale="log",
                     title=f"{name}: loss")
        ax[r][1].axhline(0.9, color="grey", ls="--", lw=1)
        ax[r][1].set(xlabel="weight updates", ylabel="training Fmax",
                     title=f"{name}: Fmax on its own training proteins")
        ax[r][2].set(xlabel="weight updates", ylabel="spread between proteins", yscale="log",
                     title=f"{name}: does the answer depend on the protein?")
        for a in ax[r]:
            a.legend(title="learning rate", fontsize=8); a.grid(alpha=0.3)
    fig.suptitle(f"Independent learning-rate sweeps, {n} proteins, {u} updates, "
                 f"group normalisation, mixed precision, no early stopping", y=1.01)
    fig.tight_layout()
    png = RESULTS / f"sweep_lr_{n}_u{u}.png"
    fig.savefig(png, dpi=120, bbox_inches="tight")
    print(f"Saved {png}")


if __name__ == "__main__":
    main()
