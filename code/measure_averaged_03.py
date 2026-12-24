"""
measure_averaged_03.py  -  read-only measurement before building the averaged 0.3 Å dataset.

For a sample of chains spread over the whole size range it measures, at a fixed
pixel size, for two orientations (the file's own axes, and the Nov3D PCA turn):
  - % atoms sharing a pixel in each plane, in at least one plane, and in ALL three planes
  - % atoms whose pixel partner is the SAME atom in all three planes (truly inseparable)
  - matrix sizes and the real file size of the three averaged matrices
    (float32, empty pixel = NaN, numpy compressed .npz), written to memory only
Then estimates the size of the full 36,635-chain set by size bands.
Nothing is written except the result tables.
"""
from pathlib import Path
import io
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import projection_protein as pp
from build_depth_maps_scaled import rotate

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
GO = ROOT / "data" / "raw" / "GeneOntology"


def averaged_matrices(c, p):
    """Three matrices, one value per pixel = mean signed distance of the atoms there; NaN = empty."""
    proj = pp.project(c, p)
    mats = {}
    for name, pl in proj["planes"].items():
        sums = np.add.reduceat(pl["atom_value"][pl["pix_atoms"]], pl["pix_start"])
        m = np.full(pl["shape"], np.nan, dtype=np.float32)
        m[pl["pix_h"], pl["pix_v"]] = sums / pl["pix_count"]
        mats[name] = m
    return proj, mats


def collision_numbers(proj, n):
    shared = {}
    key = {}
    for name, pl in proj["planes"].items():
        cnt_of_atom = np.empty(n, dtype=np.int64)
        cnt_of_atom[pl["pix_atoms"]] = np.repeat(pl["pix_count"], pl["pix_count"])
        shared[name] = cnt_of_atom > 1
        key[name] = pl["atom_h"] * (pl["shape"][1]) + pl["atom_v"]
    allthree = shared["XY"] & shared["XZ"] & shared["YZ"]
    # same partner in all three planes <=> same pixel in all three <=> same 3D cell
    cell = np.stack([proj["planes"]["XY"]["atom_h"], proj["planes"]["XY"]["atom_v"],
                     proj["planes"]["XZ"]["atom_v"]], axis=1)
    _, inv, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    same3 = cnt[inv.ravel()] > 1
    r = {f"pct_{k}": 100 * v.mean() for k, v in shared.items()}
    r["pct_any_plane"] = 100 * (shared["XY"] | shared["XZ"] | shared["YZ"]).mean()
    r["pct_all_three"] = 100 * allthree.mean()
    r["pct_same_partner_all_three"] = 100 * same3.mean()
    return r


def measure(path, p):
    atoms = pp.read_structure(path)
    xyz = atoms[["x", "y", "z"]].to_numpy(float)
    rows = []
    for orient in ("file_axes", "pca_turn"):
        c = xyz - xyz.mean(0) if orient == "file_axes" else rotate(xyz)[0]
        proj, mats = averaged_matrices(c, p)
        buf = io.BytesIO()
        np.savez_compressed(buf, **mats)
        r = dict(chain=Path(path).stem, orient=orient, atoms=len(c),
                 shape_XY="x".join(map(str, mats["XY"].shape)),
                 pixels=sum(m.size for m in mats.values()),
                 bytes_npz=buf.tell(), bytes_raw=sum(m.nbytes for m in mats.values()))
        r.update(collision_numbers(proj, len(c)))
        rows.append(r)
    return rows


def main(p=0.3, per_band=15, seed=0):
    ext = pd.read_csv(ROOT / "results" / "chain_extents.csv")
    ext = ext[ext.error.isna()].reset_index(drop=True)
    q = ext.box_needed.quantile([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .99, .999, 1]).to_numpy()
    q[-1] += 1
    ext["band"] = np.searchsorted(q, ext.box_needed, side="right") - 1
    rng = np.random.default_rng(seed)
    picks = []
    for b, g in ext.groupby("band"):
        k = len(g) if b == ext.band.max() else min(per_band, len(g))   # every chain in the top 0.1%
        picks.append(g.sample(k, random_state=int(rng.integers(1e9))))
    picks = pd.concat(picks)
    rows, t0 = [], time.time()
    for _, r in picks.iterrows():
        try:
            for row in measure(GO / r.split / f"{r.chain}.pdb", p):
                row["band"] = r.band
                rows.append(row)
        except Exception as e:
            print("failed", r.chain, e)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "projection" / "averaged_0.3A_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_chain.csv", index=False)

    counts = ext.band.value_counts()
    summ = []
    for o, g in df.groupby("orient"):
        w = g.atoms   # atom-weighted percentages
        est = sum(counts[b] * gb.bytes_npz.mean() for b, gb in g.groupby("band"))
        est_raw = sum(counts[b] * gb.bytes_raw.mean() for b, gb in g.groupby("band"))
        summ.append({"orientation": o, "chains measured": g.chain.nunique(),
                     **{c: np.average(g[c], weights=w) for c in
                        ["pct_XY", "pct_XZ", "pct_YZ", "pct_any_plane", "pct_all_three",
                         "pct_same_partner_all_three"]},
                     "est_total_GB_npz": est / 1e9, "est_total_GB_raw": est_raw / 1e9,
                     "largest_chain_MB_npz": g.bytes_npz.max() / 1e6,
                     "largest_shape": g.loc[g.pixels.idxmax(), "shape_XY"],
                     "seconds": time.time() - t0})
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(s.round(3).T.to_string())
    band = df.groupby(["orient", "band"]).agg(chains=("chain", "nunique"), median_atoms=("atoms", "median"),
                                             mean_MB=("bytes_npz", lambda x: x.mean() / 1e6),
                                             pct_all_three=("pct_all_three", "mean"))
    print(band.round(3).to_string())
    print("chains per band:", counts.sort_index().to_dict())


if __name__ == "__main__":
    main()
