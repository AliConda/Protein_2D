"""figure_representation.py - the paper's main explanatory figure.

One protein: its oriented 3D structure in the 192 A box, and the six depth maps that represent
it. Reads an existing chain's maps from data/depth_maps_192 (it does NOT rebuild them) and the
same chain's atoms from the benchmark PDB file, orienting them with the identical rotate() the
builder used, so the panels are guaranteed to show the same thing.

Nothing is trained, no configuration is changed, and no existing file is overwritten: output
goes to figures/.

  python code/figure_representation.py                      # default chain 154L-A
  python code/figure_representation.py --chain 1A0P-A
  python code/figure_representation.py --dpi 600 --formats png,tiff,pdf,eps
"""
import os, sys
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_depth_maps_192 as bd
from box_size_check import read_atoms
from build_depth_maps_192 import rotate, find_file, N, VOXEL, GAP, FIT, MISS

from research_paths import ROOT, FIGURES
bd.ROOT = ROOT
bd.GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
bd.OUT = ROOT / "data" / "depth_maps_192"
bd.CHUNKS = bd.OUT / "chunks"
MAPS = ROOT / "data" / "depth_maps_192"
OUT = FIGURES
TITLES = ["x, from -x", "x, from +x", "y, from -y", "y, from +y", "z, from -z", "z, from +z"]

# PLOS ONE: figures are at most 7.5 in (19.05 cm) wide and 8.75 in tall, 300-600 dpi,
# with legible text at final size. 8 pt is the smallest PLOS accepts.
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "sans-serif",
                     "savefig.pad_inches": 0.02})


def arg(name, default):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def oriented_atoms(chain):
    """The chain's atoms exactly where the depth-map builder put them, in box coordinates."""
    xyz, r = read_atoms(find_file(chain))
    R, _ = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    scale = min(1.0, FIT / (hi - lo).max())
    R, r, lo, hi = R * scale, r * scale, lo * scale, hi * scale
    shift = N * VOXEL / 2 - (lo + hi) / 2
    return R + shift, r, scale


def load_maps(chain):
    idx = pd.read_csv(MAPS / "index.csv")
    row = idx[(idx.chain == chain) & (idx.status == "ok")]
    if row.empty:
        raise SystemExit(f"{chain} is not in {MAPS/'index.csv'}")
    row = row.iloc[0]
    arr = np.load(MAPS / "chunks" / row.chunk_file)["maps"][int(row.position)]
    return arr, row


def box_edges(n=N):
    c = np.array([[0, 0, 0], [n, 0, 0], [n, n, 0], [0, n, 0],
                  [0, 0, n], [n, 0, n], [n, n, n], [0, n, n]], float)
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
    return [[c[i], c[j]] for i, j in e]


def crop_window(mp, margin=10):
    """A single square window, the same for all six maps, holding every pixel that hits the
    protein plus a margin. The stored maps are 192 x 192 and mostly empty; the crop is for
    legibility only and is stated in the caption."""
    hit = (mp >= 0).any(0)
    r, c = np.where(hit)
    lo = max(0, min(r.min(), c.min()) - margin)
    hi = min(N, max(r.max(), c.max()) + margin + 1)
    return lo, hi


def make(chain="154L-A", dpi=600, formats=("png", "tiff", "pdf")):
    mp, row = load_maps(chain)
    P, r, scale = oriented_atoms(chain)
    lo, hi = crop_window(mp)

    fig = plt.figure(figsize=(7.5, 3.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.5, 1, 1, 1], wspace=0.12, hspace=0.20,
                          left=0.005, right=0.90, top=0.92, bottom=0.02)

    # ---- panel A: the oriented structure ------------------------------------
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    o = np.argsort(P[:, 2])
    # one neutral colour: the maps carry the colour scale, and reusing it here would imply
    # that the two panels share a meaning
    ax.scatter(P[o, 0], P[o, 1], P[o, 2], color="#4a6fa5", s=3.2,
               linewidths=0, alpha=0.85, rasterized=True)
    c0 = P.mean(0)
    half = (P.max(0) - P.min(0)).max() / 2 + 6
    for d, lab, col in [(0, "x", "#c0392b"), (1, "y", "#c0392b"), (2, "z", "#c0392b")]:
        v = np.zeros(3); v[d] = 1
        for s in (+1, -1):
            tail = c0 + v * s * half * 1.32
            ax.quiver(*tail, *(-v * s * half * 0.30), color=col, linewidth=0.8,
                      arrow_length_ratio=0.35)
        tip = c0 + v * half * 1.45
        ax.text(*tip, lab, color=col, fontsize=7, ha="center", va="center")
    for lim, c in ((ax.set_xlim, c0[0]), (ax.set_ylim, c0[1]), (ax.set_zlim, c0[2])):
        lim(c - half * 1.25, c + half * 1.25)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=16, azim=-58); ax.set_axis_off()
    ax.text2D(0.0, 0.99, f"A   {chain}, oriented",
              transform=ax.transAxes, fontsize=8, va="top")

    # inset: the same protein inside the whole stored box, to scale
    ins = fig.add_axes([0.005, 0.045, 0.165, 0.33], projection="3d")
    ins.add_collection3d(Line3DCollection(box_edges(), colors="0.6", linewidths=0.45))
    ins.scatter(P[::4, 0], P[::4, 1], P[::4, 2], s=0.7, color="#2c7fb8", linewidths=0,
                rasterized=True)
    ins.set_xlim(0, N); ins.set_ylim(0, N); ins.set_zlim(0, N)
    ins.set_box_aspect((1, 1, 1)); ins.view_init(elev=16, azim=-58); ins.set_axis_off()
    ins.text2D(0.5, 0.11, "the same chain in the\nstored 192 \u00c5 box", transform=ins.transAxes,
               fontsize=6.5, ha="center", va="top")

    # ---- panels B-G: the six depth maps -------------------------------------
    # The rays start at the box wall, so every depth carries the same large stretch of empty
    # space before the protein. Mapping colour from 0 would flatten the surface relief the
    # representation is about, so the scale starts at the smallest depth in these six maps.
    vmin = float(mp[mp >= 0].min()); vmax = float(mp[mp >= 0].max())
    axes, im = [], None
    for k in range(6):
        a = fig.add_subplot(gs[k % 2, 1 + k // 2])
        m2 = mp[k].astype(float); m2[mp[k] == MISS] = np.nan
        im = a.imshow(m2[lo:hi, lo:hi].T, origin="lower", cmap="viridis_r", vmin=vmin, vmax=vmax,
                      interpolation="nearest", rasterized=True)
        a.set_title(f"{'BCDEFG'[k]}   {TITLES[k]}", loc="left", pad=1.5, fontsize=8)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.5); s.set_color("0.5")
        axes.append(a)
    # scale bar on the first map, same 20 A as panel A
    axes[0].plot([3, 23], [4, 4], color="k", linewidth=1.2)
    axes[0].text(13, 6, "20 \u00c5", fontsize=6.5, ha="center", va="bottom")

    cb = fig.colorbar(im, ax=axes, fraction=0.030, pad=0.015, aspect=28)
    cb.set_label("depth: empty space before the atom (\u00c5)", fontsize=7)
    cb.ax.tick_params(length=2, labelsize=6.5)
    cb.outline.set_linewidth(0.4)
    fig.text(0.995, 0.015, "white: ray misses", fontsize=6.5, va="bottom", ha="right")

    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        p = OUT / f"Fig1_representation_{chain.replace('-', '_')}.{ext}"
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(p, dpi=dpi, **kw)
        written.append(f"{p.name} ({p.stat().st_size/1e6:.1f} MB)")
    plt.close(fig)
    print(f"chain {chain}: {len(P):,} atoms, scale {scale:g}, depth range 0-{vmax:.0f} A, "
          f"miss pixels {(mp == MISS).mean():.1%}, crop window {lo}-{hi} of 0-192")
    print("written to", OUT)
    for w in written:
        print("  ", w)


if __name__ == "__main__":
    make(chain=arg("--chain", "154L-A"), dpi=int(arg("--dpi", "600")),
         formats=tuple(arg("--formats", "png,tiff,pdf").split(",")))
