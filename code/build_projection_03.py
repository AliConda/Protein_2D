"""
build_projection_03.py  -  the author's projection matrices for every GO benchmark chain, 0.3 A pixels

For every one of the 36,635 benchmark chains this makes three matrices, XY, XZ and YZ,
and saves them to data/projection_0.3A.

What each matrix holds
  The protein is first centred (centre = plain mean of its atom positions) and then
  turned onto its own main axes exactly as Nov3D does (x = longest direction), using the
  same rotate() function as build_depth_maps_scaled.py, so the two representations are
  directly comparable.
  Every atom then goes into all three matrices:
    XY matrix: pixel chosen by the atom's (x, y); value = signed perpendicular distance
               of the atom from the XY plane
    XZ matrix: pixel chosen by (x, z);            value = signed perpendicular distance
               from the XZ plane
    YZ matrix: pixel chosen by (y, z);            value = signed perpendicular distance
               from the YZ plane
  The sign is kept, so atoms on either side of a plane are told apart. Because the three
  planes pass through the protein's centre, these signed perpendicular distances are equal
  to the remaining Cartesian coordinate (z, y and x respectively).

Pixel size
  Fixed at 0.3 A for every protein. Matrix dimensions therefore vary from protein to
  protein (a big protein gets a big matrix). No padding and no per-protein rescaling.

One value per pixel (the author's choice)
  When several atoms fall on the same pixel, the pixel stores the MEAN of their signed
  perpendicular distances. Empty pixels are stored as NaN ("not a number" = empty).
  Because of this averaging, the original atom positions can NOT be rebuilt exactly from
  these matrices: for atoms that share a pixel only their average survives. This is a
  deliberate choice by the author, not an oversight. (Measured on 202 chains at 0.3 A after the
  turn: about 10% of atoms share a pixel in XY, 12% in XZ, 21% in YZ, and no atom shares
  the same partner in all three planes.)

Reused code (nothing re-written)
  projection_protein.read_structure : reader, with the two-letter chain ID fix from
                                      box_size_check.py; water out, first alternative
                                      location only, modified amino acids kept
  projection_protein.project        : the projecting
  measure_averaged_03.averaged_matrices : the averaging step
  build_depth_maps_scaled.rotate    : centring + Nov3D PCA turn and sign rule

Storage (in data/projection_0.3A/)
  chunks/<split>_NNNN.npz : up to 100 chains each. For chain C there are three float32
                            arrays named C__XY, C__XZ, C__YZ (sizes differ per chain).
                            Row index = first axis of the name (x for XY and XZ, y for YZ),
                            column index = second axis.
  chunks/<split>_NNNN.csv : one row per chain in that chunk: matrix dimensions, number of
                            atoms, grid corner (grid_min_x/y/z, A) and atoms sharing a pixel
  index.csv               : all chunk tables together
  Pixel (i, j) of the XY matrix covers x from grid_min_x + 0.3*i to grid_min_x + 0.3*(i+1),
  and likewise for the other matrices, so pixel positions can be turned back into A.
Resumable: a chunk whose .csv already exists is skipped, so the run can be stopped and
started again at any time.

Jupyter, step 1 (one chain, print + picture, saves nothing):
  %run "code/build_projection_03.py" --one 154L-A_1
Jupyter, step 2 (all chains; optional time limit in seconds, re-run to continue):
  %run "code/build_projection_03.py" --all
  %run "code/build_projection_03.py" --all 3600
"""
import sys, csv, time
from pathlib import Path
import numpy as np

# make sure Python looks in the code folder for the helper files (by fixed path too,
# because on some drives Path(__file__).resolve() gives a different spelling of the folder)
for _d in (str(Path(__file__).parent), str(Path(__file__).resolve().parent)):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import projection_protein as pp                         # reader + projecting
from measure_averaged_03 import averaged_matrices       # averaging step
from build_depth_maps_scaled import rotate              # Nov3D centre + PCA turn

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
OUT = ROOT / "data" / "projection_0.3A"
CHUNKS = OUT / "chunks"
SPLITS = ["train", "valid", "test"]

PIXEL = 0.3            # A per pixel, same for every protein
PER_CHUNK = 100
PLANE_NAMES = ["XY", "XZ", "YZ"]


def make_one(pdb_path):
    """Read, centre + turn, project, average. Returns (dict of 3 matrices, info dict)."""
    atoms = pp.read_structure(pdb_path)
    xyz = atoms[["x", "y", "z"]].to_numpy(float)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    c, vals = rotate(xyz)                               # centred and turned, A
    proj, mats = averaged_matrices(c, PIXEL)
    info = {"n_atoms": len(c)}
    for name in PLANE_NAMES:
        info[f"rows_{name}"], info[f"cols_{name}"] = mats[name].shape
    for k, a in enumerate("xyz"):
        info[f"grid_min_{a}"] = round(float(proj["grid_min"][k]), 5)
    for name in PLANE_NAMES:                            # share of atoms that sit in a shared pixel
        pl = proj["planes"][name]
        info[f"pct_shared_{name}"] = round(100 * float((pl["pix_count"][pl["pix_count"] > 1]).sum()) / len(c), 2)
    info.update(eig1=round(vals[0], 2), eig2=round(vals[1], 2), eig3=round(vals[2], 2))
    return mats, info


def find_file(name):
    for s in SPLITS:
        hits = sorted((GO_DIR / s).glob(f"{name}*.pdb"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no file starting with {name} in {GO_DIR}")


def run_one(name):
    """Step 1: one chain, print its numbers and show the 3 matrices. Saves nothing."""
    p = find_file(name)
    t = time.time()
    mats, info = make_one(p)
    print(f"{p.parent.name}/{p.name}  ({time.time() - t:.2f} s)")
    for k, v in info.items():
        print(f"  {k}: {v}")
    for n_, m in mats.items():
        print(f"  {n_}: {m.shape[0]} x {m.shape[1]} pixels, filled {np.isfinite(m).sum():,} "
              f"({100 * np.isfinite(m).mean():.1f}%), values {np.nanmin(m):.1f} to {np.nanmax(m):.1f} A")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, (n_, m) in zip(ax, mats.items()):
        lim = np.nanmax(np.abs(m))
        im = a.imshow(m.T, origin="lower", cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
        a.set_title(f"{n_}: signed distance from the {n_} plane (A)")
        a.set_xlabel(f"{n_[0]} pixel"); a.set_ylabel(f"{n_[1]} pixel")
        fig.colorbar(im, ax=a, shrink=.7)
    fig.suptitle(f"{p.stem}: {PIXEL} A pixels. Red = one side of the plane, blue = the other, white = empty")
    fig.tight_layout(); plt.show()
    return mats, info


def run_all(time_limit=None):
    """Step 2: every chain, saved in chunks of 100 per split. Resumable."""
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    jobs = []                                           # (split, chunk number, files)
    for s in SPLITS:
        files = sorted((GO_DIR / s).glob("*.pdb"))
        for c in range(0, len(files), PER_CHUNK):
            jobs.append((s, c // PER_CHUNK, files[c:c + PER_CHUNK]))
    todo = [j for j in jobs if not (CHUNKS / f"{j[0]}_{j[1]:04d}.csv").exists()]
    print(f"{sum(len(j[2]) for j in jobs):,} chains -> {len(jobs)} chunks, {PIXEL} A pixels. "
          f"Done already: {len(jobs) - len(todo)}, to do: {len(todo)}")

    for k, (s, c, files) in enumerate(todo):
        if time_limit and time.time() - t0 > time_limit:
            print("Time limit reached: re-run to continue."); break
        name = f"{s}_{c:04d}"
        arrays, rows = {}, []
        for p in files:
            row = {"file": p.name, "chain": p.stem, "split": s, "chunk_file": name + ".npz"}
            try:
                mats, info = make_one(p)
            except Exception as e:
                row["status"] = f"skipped: {e}"; rows.append(row); continue
            for n_, m in mats.items():
                arrays[f"{p.stem}__{n_}"] = m
            row.update(status="ok", **info)
            rows.append(row)
        np.savez_compressed(CHUNKS / f"{name}.npz", **arrays)
        with open(CHUNKS / f"{name}.csv", "w", newline="") as f:   # written last = chunk finished
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(x for r_ in rows for x in r_)))
            w.writeheader(); w.writerows(rows)
        if k % 10 == 0 or k == len(todo) - 1:
            print(f"chunk {name}: {len(rows)} chains, {k + 1}/{len(todo)} done, {time.time() - t0:.0f} s")

    done = sorted(CHUNKS.glob("*.csv"))
    allrows = [x for p in done for x in csv.DictReader(open(p, newline=""))]
    cols = list(dict.fromkeys(k for x in allrows for k in x))
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(allrows)
    ok = [x for x in allrows if x["status"] == "ok"]
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    print(f"\nChunks done {len(done)}/{len(jobs)}. Chains with matrices: {len(ok):,}. "
          f"Skipped: {len(allrows) - len(ok)}. Disk: {gb:.2f} GB.")
    if ok:
        for n_ in PLANE_NAMES:
            px = sorted(int(x[f"rows_{n_}"]) * int(x[f"cols_{n_}"]) for x in ok)
            sh = sorted(float(x[f"pct_shared_{n_}"]) for x in ok)
            print(f"  {n_}: pixels per matrix median {px[len(px)//2]:,}, largest {px[-1]:,}; "
                  f"atoms sharing a pixel median {sh[len(sh)//2]:.1f}%")
    for x in allrows:
        if x["status"] != "ok": print("  ", x["split"], x["file"], x["status"])


def load_chain(chain, index=None):
    """Read back the three matrices of one chain, e.g. load_chain('154L-A_1')."""
    import pandas as pd
    index = pd.read_csv(OUT / "index.csv") if index is None else index
    r = index[(index.chain == chain) & (index.status == "ok")].iloc[0]
    with np.load(CHUNKS / r.chunk_file) as z:
        return {n_: z[f"{chain}__{n_}"] for n_ in PLANE_NAMES}


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1] if len(args) > i + 1 else "154L-A_1")
    elif "--all" in args:
        nums = [a for a in args if not a.startswith("-")]
        run_all(float(nums[0]) if nums else None)
    else:
        print(__doc__)
