"""
stack_depth_experiment.py  -  Projection protein data, step 2

Question: if each pixel may hold several values (a "stack" of K layers, like the
colour channels of an image), how many layers K are needed so that NO atom is
lost, and how many numbers does that cost?

For every protein, pixel size and plane (XY, XZ, YZ) it records:
  - matrix size (pixels), atoms, collision counts (as in projection_protein.py)
  - max atoms in one pixel  = the stack depth K needed to keep every atom
  - atoms that would NOT fit with K = 1, 2, 3, 4 layers
Cost of a K-layer matrix = horizontal pixels x vertical pixels x K numbers per plane.
Reference costs: plain atom list = 3 numbers per atom (x, y, z);
Nov3D maps = 6 x 192 x 192 (GO benchmark) or 6 x 513 x 513 (fly study).

Uses the same reading, centring (centroid) and pixel rules as projection_protein.py.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import projection_protein as pp

PIXEL_SIZES = (0.5, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05)
KS = (1, 2, 3, 4)


def stack_rows(path, pixel_sizes=PIXEL_SIZES, centre_method="centroid"):
    atoms = pp.read_structure(path)
    xyz = atoms[["x", "y", "z"]].to_numpy(float)
    c = xyz - pp.protein_centre(xyz, centre_method)
    rows = []
    for p in pixel_sizes:
        proj = pp.project(c, p)
        for name, pl in proj["planes"].items():
            cnt = pl["pix_count"]
            r = dict(protein=Path(path).stem, pixel_size_A=p, plane=name, atoms=len(c),
                     pixels=pl["shape"][0] * pl["shape"][1],
                     occupied_pixels=len(cnt),
                     atoms_in_collisions=int(cnt[cnt > 1].sum()),
                     depth_needed=int(cnt.max()))
            for k in KS:
                r[f"lost_K{k}"] = int(np.maximum(cnt - k, 0).sum())
            rows.append(r)
    return rows


def run(paths, pixel_sizes=PIXEL_SIZES):
    rows = []
    for i, p in enumerate(paths):
        try:
            rows += stack_rows(p, pixel_sizes)
        except Exception as e:
            print("failed", p, e)
    return pd.DataFrame(rows)


def summarise(df):
    """One row per pixel size, pooled over proteins and the three planes."""
    out = []
    for p, g in df.groupby("pixel_size_A"):
        per_prot = g.groupby("protein").agg(atoms=("atoms", "first"), pixels=("pixels", "sum"),
                                            depth=("depth_needed", "max"))
        r = {"pixel size (Å)": p,
             "% atoms in collisions": 100 * g.atoms_in_collisions.sum() / g.atoms.sum()}
        for k in KS:
            r[f"% proteins fully kept, K={k}"] = 100 * (per_prot.depth <= k).mean()
        r["worst pixel, any protein"] = int(g.depth_needed.max())
        for k in (1, 2, 3):
            r[f"% atoms lost, K={k}"] = 100 * g[f"lost_K{k}"].sum() / g.atoms.sum()
        r["median pixels (3 planes)"] = per_prot.pixels.median()
        r["median filled %"] = 100 * (g.groupby("protein").occupied_pixels.sum()
                                      / per_prot.pixels).median()
        out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/projection/stack_depth")
    a = ap.parse_args()
    files = sorted(Path(a.folder).glob("*.pdb"))
    rng = np.random.default_rng(a.seed)
    pick = [files[i] for i in sorted(rng.choice(len(files), min(a.n, len(files)), replace=False))]
    df = run(pick)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_protein_plane.csv", index=False)
    s = summarise(df)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(s.round(2).to_string(index=False))
