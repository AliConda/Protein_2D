"""
build_projection_hydro_03.py  -  the third channel: hydrophobicity, on the same 0.3 A grid

WHY
  The shape-only projection matrices lose to the Nov3D depth maps (valid Fmax 0.2646 vs
  0.3259 on function, 0.2746 vs 0.3466 on cell location). Shape is all they carry. The one
  chemical property that should mark where a protein lives is how greasy its surface is: a
  membrane protein has a greasy band round its middle where it sits in the fatty membrane,
  a protein floating in the watery inside of the cell is water-loving all over. This script
  adds that as a third channel, from a table already decided by the residue names in the file.

WHAT IT MAKES
  One matrix per plane (XY, XZ, YZ) per chain, on EXACTLY the same grid and the same 0.3 A
  pixels as data/projection_0.3A: same reader, same centring, same Nov3D turn, same pixel
  index. The only difference is what is stored in the pixel:

      data/projection_0.3A        pixel = mean SIGNED DISTANCE of its atoms from the plane (A)
      data/projection_0.3A_hydro  pixel = mean KYTE-DOOLITTLE HYDROPHOBICITY of its atoms

  Same averaging rule in a shared pixel (the author's decision, 17 Dec), so the two channels always
  describe the same set of atoms. Empty pixel = NaN.

  This folder is a COMPANION to data/projection_0.3A, not a replacement: it holds the
  hydrophobicity matrices only. The existing 2-channel data is left untouched, bit for bit,
  so the comparison between 2 channels and 3 channels stays honest. The chunk files are cut
  the same way and carry the same names (train_0000.npz and so on), so chain C's matrices are
  in the same-named chunk in both folders. mf_train_projection.py --hydro opens the two and
  stacks them: channel 0 distance, channel 1 mask, channel 2 hydrophobicity.

THE VALUE
  Kyte-Doolittle, from the three-letter residue name already on every ATOM line. The whole
  residue shares one number (ILE +4.5 greasiest, ARG -4.5 most water-loving). Modified amino
  acids such as MSE take the value of the ordinary amino acid they are a copy of; a residue
  name in neither list (UNK, a ligand) is left out of the average rather than given a made-up
  number. The table, the parent list and the reasoning are in code/hydrophobicity.py.
  Stored RAW (-4.5 to +4.5 A-less units). The division by 4.5 that brings it into -1 to +1,
  matching the distance channel's division by 30 A, happens in the training script, so the
  scaling can be changed later without rebuilding 2 GB.

DISK
  About the same as data/projection_0.3A, so roughly 2.2 GB, and the same build time.

Jupyter, in order:
  Step 0, prove the table lands on real chains (seconds, no GPU, writes nothing):
    %run "code/build_projection_hydro_03.py" --check
  Step 1, one chain with a picture (writes nothing):
    %run "code/build_projection_hydro_03.py" --one 154L-A_1
  Step 2, all 36,635 chains (hours; stop and re-run whenever, it continues):
    %run "code/build_projection_hydro_03.py" --all
    %run "code/build_projection_hydro_03.py" --all 3600
"""
import sys
import csv
import time
from pathlib import Path
import numpy as np

for _d in (str(Path(__file__).parent), str(Path(__file__).resolve().parent)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import projection_protein as pp                          # reader + projecting
from build_depth_maps_scaled import rotate               # Nov3D centre + PCA turn
from hydrophobicity import KD, KD_ALL, PARENT, atom_values

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
DIST_OUT = ROOT / "data" / "projection_0.3A"             # the existing 2-channel data: read only
OUT = ROOT / "data" / "projection_0.3A_hydro"            # the new companion folder
CHUNKS = OUT / "chunks"
SPLITS = ["train", "valid", "test"]

PIXEL = 0.3
PER_CHUNK = 100                                          # must match build_projection_03.py
PLANE_NAMES = ["XY", "XZ", "YZ"]


# ------------------------------------------------------------------ the matrices
def hydro_matrices(coords, res_names, pixel=PIXEL):
    """Three matrices of mean hydrophobicity per pixel, NaN where no known residue landed.

    coords    the already centred and turned atom coordinates (N x 3, A)
    res_names the res_name of every atom, in the same order

    Returns (proj, mats, stats). proj is the same projection object the distance build uses,
    so the grid is identical by construction; stats reports the unknown residues."""
    vals, known = atom_values(res_names)
    proj = pp.project(coords, pixel)
    mats = {}
    for name, pl in proj["planes"].items():
        order = pl["pix_atoms"]
        start = pl["pix_start"]
        s = np.add.reduceat(vals[order] * known[order], start)      # sum of the known values
        n = np.add.reduceat(known[order].astype(np.float64), start)  # how many were known
        m = np.full(pl["shape"], np.nan, dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)
        m[pl["pix_h"], pl["pix_v"]] = mean
        mats[name] = m
    bad = [str(r) for r, k in zip(res_names, known) if not k]
    stats = {"n_atoms": len(vals), "n_unknown_atoms": int((~known).sum()),
             "unknown_names": sorted(set(bad))}
    return proj, mats, stats


def make_one(pdb_path):
    """Read, centre + turn, project, average the hydrophobicity. Returns (mats, info)."""
    atoms = pp.read_structure(pdb_path)
    xyz = atoms[["x", "y", "z"]].to_numpy(float)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    c, vals = rotate(xyz)
    proj, mats, st = hydro_matrices(c, atoms.res_name.values)
    info = {"n_atoms": len(c), "n_unknown_atoms": st["n_unknown_atoms"],
            "pct_unknown_atoms": round(100.0 * st["n_unknown_atoms"] / max(len(c), 1), 3),
            "unknown_names": "|".join(st["unknown_names"][:10])}
    for name in PLANE_NAMES:
        info[f"rows_{name}"], info[f"cols_{name}"] = mats[name].shape
    for name in PLANE_NAMES:
        m = mats[name]
        info[f"mean_{name}"] = round(float(np.nanmean(m)), 4) if np.isfinite(m).any() else None
    return mats, info


def find_file(name):
    for s in SPLITS:
        hits = sorted((GO_DIR / s).glob(f"{name}*.pdb"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no file starting with {name} in {GO_DIR}")


# ------------------------------------------------------------------ step 0: the check
def check(n_chains=12):
    """Proves the table lands on real chains. Reads a handful of PDB files, writes nothing,
    touches no GPU. Prints: the table itself, what a few named residues got, how many atoms
    had no value, and what the finished channel looks like next to the distance channel."""
    import pandas as pd
    print(f"Kyte-Doolittle table: {len(KD)} standard amino acids, {len(PARENT)} modified ones "
          f"mapped to their parent, {len(KD_ALL)} names in all.")
    print("  greasiest:", ", ".join(f"{k} {v:+.1f}" for k, v in
                                    sorted(KD.items(), key=lambda kv: -kv[1])[:4]))
    print("  most water-loving:", ", ".join(f"{k} {v:+.1f}" for k, v in
                                            sorted(KD.items(), key=lambda kv: kv[1])[:4]))
    print("  modified examples:", ", ".join(f"{m}->{p} {KD[p]:+.1f}" for m, p in
                                            list(PARENT.items())[:5]))

    files = []
    for s in SPLITS:
        files += sorted((GO_DIR / s).glob("*.pdb"))[:n_chains // len(SPLITS) + 1]
    files = files[:n_chains]
    print(f"\nReading {len(files)} real chains ({', '.join(f.stem for f in files[:4])}, ...)")

    rows, unknown_total, atom_total, seen_unknown = [], 0, 0, {}
    first = True
    for p in files:
        atoms = pp.read_structure(p)
        xyz = atoms[["x", "y", "z"]].to_numpy(float)
        c, _ = rotate(xyz)
        proj, mats, st = hydro_matrices(c, atoms.res_name.values)
        v, known = atom_values(atoms.res_name.values)
        atom_total += len(v)
        unknown_total += st["n_unknown_atoms"]
        for nm in st["unknown_names"]:
            seen_unknown[nm] = seen_unknown.get(nm, 0) + 1

        if first:
            first = False
            print(f"\nAtom-by-atom proof on {p.stem}: every atom of a residue carries that "
                  f"residue's number")
            show = atoms.assign(kd=v, known=known)
            cols = ["atom_name", "res_name", "res_num", "kd"]
            print(show[cols].head(12).to_string(index=False))
            per_res = show.groupby(["res_num", "res_name"], sort=True).kd.agg(["first", "nunique",
                                                                              "count"]).head(8)
            print("  first 8 residues (nunique must be 1: one value per residue):")
            print(per_res.to_string())
            seq_ok = all(KD_ALL.get(str(r).upper(), None) == k or not kk
                         for r, k, kk in zip(show.res_name, show.kd, show.known))
            print(f"  every atom's value equals its residue's table entry: {seq_ok}")

        # the distance matrices of the same chain, for the side-by-side comparison
        from measure_averaged_03 import averaged_matrices
        _, dmats = averaged_matrices(c, PIXEL)
        same_shape = all(dmats[n].shape == mats[n].shape for n in PLANE_NAMES)
        # every pixel with a hydrophobicity value must be a pixel that holds atoms, and when no
        # atom was left out the two channels must be filled in exactly the same pixels
        subset = all(bool((~np.isfinite(dmats[n]) & np.isfinite(mats[n])).sum() == 0)
                     for n in PLANE_NAMES)
        if st["n_unknown_atoms"] == 0:
            same_pixels = all(np.array_equal(np.isfinite(dmats[n]), np.isfinite(mats[n]))
                              for n in PLANE_NAMES)
        else:
            same_pixels = subset
        rows.append(dict(chain=p.stem, atoms=len(v), unknown=st["n_unknown_atoms"],
                         grid_same=same_shape, filled_same=bool(subset and same_pixels),
                         hyd_min=round(float(np.nanmin(mats["XY"])), 2),
                         hyd_max=round(float(np.nanmax(mats["XY"])), 2),
                         hyd_mean=round(float(np.nanmean(mats["XY"])), 3),
                         dist_min=round(float(np.nanmin(dmats["XY"])), 1),
                         dist_max=round(float(np.nanmax(dmats["XY"])), 1)))

    df = pd.DataFrame(rows)
    print(f"\nPer chain (hyd_* = XY hydrophobicity channel, dist_* = XY distance channel, A):")
    print(df.to_string(index=False))
    print(f"\ngrid_same True everywhere means the hydrophobicity matrices sit on exactly the same "
          f"grid as the existing distance matrices, pixel for pixel.")
    print(f"Residues with no table entry: {unknown_total:,} atoms of {atom_total:,} "
          f"({100.0 * unknown_total / max(atom_total, 1):.4f}%)"
          + (f"; names seen: {', '.join(sorted(seen_unknown))}" if seen_unknown
             else "; none at all in this sample"))
    print(f"\nAfter the division by 4.5 the training script will see this channel as "
          f"{df.hyd_min.min() / 4.5:+.2f} to {df.hyd_max.max() / 4.5:+.2f}, "
          f"the same size of number as the distance channel (divided by 30 A).")


# ------------------------------------------------------------------ step 1: one chain
def run_one(name="154L-A_1"):
    p = find_file(name)
    t = time.time()
    mats, info = make_one(p)
    print(f"{p.parent.name}/{p.name}  ({time.time() - t:.2f} s)")
    for k, v in info.items():
        print(f"  {k}: {v}")
    for n_, m in mats.items():
        print(f"  {n_}: {m.shape[0]} x {m.shape[1]} pixels, filled {np.isfinite(m).sum():,} "
              f"({100 * np.isfinite(m).mean():.1f}%), values {np.nanmin(m):.1f} to {np.nanmax(m):.1f}")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, (n_, m) in zip(ax, mats.items()):
        im = a.imshow(m.T, origin="lower", cmap="RdYlBu_r", vmin=-4.5, vmax=4.5,
                      interpolation="nearest")
        a.set_title(f"{n_}: mean hydrophobicity per pixel")
        a.set_xlabel(f"{n_[0]} pixel"); a.set_ylabel(f"{n_[1]} pixel")
        fig.colorbar(im, ax=a, shrink=.7)
    fig.suptitle(f"{p.stem}: Kyte-Doolittle, {PIXEL} A pixels. "
                 f"Red = greasy (water-hating), blue = water-loving, white = empty")
    fig.tight_layout(); plt.show()
    return mats, info


# ------------------------------------------------------------------ step 2: everything
def run_all(time_limit=None):
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in SPLITS:
        files = sorted((GO_DIR / s).glob("*.pdb"))
        for c in range(0, len(files), PER_CHUNK):
            jobs.append((s, c // PER_CHUNK, files[c:c + PER_CHUNK]))
    todo = [j for j in jobs if not (CHUNKS / f"{j[0]}_{j[1]:04d}.csv").exists()]
    print(f"{sum(len(j[2]) for j in jobs):,} chains -> {len(jobs)} chunks, {PIXEL} A pixels, "
          f"hydrophobicity only. Done already: {len(jobs) - len(todo)}, to do: {len(todo)}")
    print(f"Writing to {OUT}. {DIST_OUT} is not touched.")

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
                arrays[f"{p.stem}__{n_}_H"] = m
            row.update(status="ok", **info)
            rows.append(row)
        np.savez_compressed(CHUNKS / f"{name}.npz", **arrays)
        with open(CHUNKS / f"{name}.csv", "w", newline="") as f:     # written last = chunk finished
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
        unk = sum(int(x["n_unknown_atoms"]) for x in ok)
        tot = sum(int(x["n_atoms"]) for x in ok)
        names = sorted({n for x in ok for n in x["unknown_names"].split("|") if n})
        print(f"  Atoms with no Kyte-Doolittle value: {unk:,} of {tot:,} "
              f"({100.0 * unk / max(tot, 1):.4f}%)"
              + (f". Names: {', '.join(names[:25])}" if names else ". None."))
        means = sorted(float(x["mean_XY"]) for x in ok if x["mean_XY"] not in ("", "None"))
        print(f"  Mean hydrophobicity per chain (XY): median {means[len(means) // 2]:+.2f}, "
              f"range {means[0]:+.2f} to {means[-1]:+.2f} (a whole-protein average is normally "
              f"slightly negative: proteins are more water-loving than greasy overall)")
    if len(done) == len(jobs):
        verify()
    for x in allrows:
        if x["status"] != "ok":
            print("  ", x["split"], x["file"], x["status"])


def verify(n=200):
    """Checks a sample of chains against the existing distance matrices: same chunk, same shape."""
    import pandas as pd
    di = pd.read_csv(DIST_OUT / "index.csv")
    hi = pd.read_csv(OUT / "index.csv")
    di, hi = di[di.status == "ok"], hi[hi.status == "ok"]
    m = di.merge(hi, on="chain", suffixes=("_d", "_h"))
    bad_chunk = int((m.chunk_file_d != m.chunk_file_h).sum())
    bad_shape = 0
    for p_ in PLANE_NAMES:
        bad_shape += int(((m[f"rows_{p_}_d"] != m[f"rows_{p_}_h"]) |
                          (m[f"cols_{p_}_d"] != m[f"cols_{p_}_h"])).sum())
    print(f"\nVerify: {len(m):,} chains in both folders "
          f"(distance {len(di):,}, hydrophobicity {len(hi):,}). "
          f"Chunk file differs: {bad_chunk}. Matrix shape differs: {bad_shape}. "
          f"{'Both zero: the two folders line up exactly.' if bad_chunk == bad_shape == 0 else 'PROBLEM.'}")
    return bad_chunk == 0 and bad_shape == 0


def load_chain(chain, index=None):
    """Read back one chain's three hydrophobicity matrices."""
    import pandas as pd
    index = pd.read_csv(OUT / "index.csv") if index is None else index
    r = index[(index.chain == chain) & (index.status == "ok")].iloc[0]
    with np.load(CHUNKS / r.chunk_file) as z:
        return {n_: z[f"{chain}__{n_}_H"] for n_ in PLANE_NAMES}


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--check" in args:
        check()
    elif "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1] if len(args) > i + 1 else "154L-A_1")
    elif "--verify" in args:
        verify()
    elif "--all" in args:
        nums = [a for a in args if not a.startswith("-")]
        run_all(float(nums[0]) if nums else None)
    else:
        print(__doc__)
