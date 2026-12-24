"""
build_depth_maps_192.py  -  Nov3D maps for the GO benchmark proteins

A copy of Nov3D/depth_maps_513/code/04_build_depth_maps_513.py (that file is not changed).
Changed from the original:
  1. Cube is 192 x 192 x 192 voxels of 1 A (was 513).
  2. Shrink step: a chain longer than 188 A (192 minus a 2-voxel gap at each wall) is scaled
     down evenly in all directions, atom sizes included, so it just fits. Its scale factor is saved
     (1.0 for chains that already fit).
  3. Reads the GO benchmark PDB files (data/raw/GeneOntology/train, valid, test) with read_atoms()
     from box_size_check.py (handles the two-letter chain IDs, skips hydrogens and water).
  4. Saves to data/depth_maps_192, with each chain's split in the table.

Everything else is the same as the original: centre + PCA turn with the same sign rule,
the middle of the protein's box goes at the middle of the cube, 6 maps per protein,
value = empty voxels before the ray hits the protein, -1 = miss.

Maps (each 192 x 192, int16):
    0 x_from_minus  1 x_from_plus   (pixels [y, z])
    2 y_from_minus  3 y_from_plus   (pixels [x, z])
    4 z_from_minus  5 z_from_plus   (pixels [x, y])

Storage (in data/depth_maps_192/):
  chunks/<split>_NNNN.npz : up to 100 chains each, array "maps" shape (n, 6, 192, 192) int16
  chunks/<split>_NNNN.csv : which chain sits at which position in that chunk
  index.csv               : all chunk tables together
Resumable: chunks already on disk are skipped.

Jupyter, step 1 (one chain + picture):
  %run "code/build_depth_maps_192.py" --one 154L-A_1
Jupyter, step 2 (all chains; optional time limit in seconds, re-run to continue):
  %run "code/build_depth_maps_192.py" --all
  %run "code/build_depth_maps_192.py" --all 3600
"""
import sys, csv, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_size_check import read_atoms          # the reader already fixed for the benchmark files

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
OUT = ROOT / "data" / "depth_maps_192"
CHUNKS = OUT / "chunks"
SPLITS = ["train", "valid", "test"]

N = 192                                        # cube side in voxels
VOXEL = 1.0                                    # A
GAP = 2                                        # empty voxels kept at each wall
FIT = N * VOXEL - 2 * GAP * VOXEL              # 188 A: longest length that fits without shrinking
MISS = -1
PER_CHUNK = 100
MAP_NAMES = ["x_from_minus", "x_from_plus", "y_from_minus", "y_from_plus", "z_from_minus", "z_from_plus"]


def rotate(xyz):
    """centre + PCA + sign rule, exactly as in the original Nov3D code"""
    c = xyz - xyz.mean(0)
    vals, vecs = np.linalg.eigh(c.T @ c / len(c))
    order = np.argsort(vals)[::-1]
    vals, V = vals[order], vecs[:, order].copy()
    for k in (0, 1):
        if np.mean((c @ V[:, k]) ** 3) < 0:
            V[:, k] *= -1
    V[:, 2] = np.cross(V[:, 0], V[:, 1])
    return c @ V, vals


# pixel offsets around an atom centre: radius <= 1.8 A -> at most 3 pixels each way
OFF = np.array([(a, b) for a in range(-3, 4) for b in range(-3, 4)])


def depth_maps(g, r):
    """g = atom centres in voxel units (cube runs 0..N, voxel i has centre i + 0.5). Returns (6, N, N) int16.
    Unchanged from the original."""
    out = np.full((6, N, N), MISS, dtype=np.int16)
    for a, (p, q) in enumerate([(1, 2), (0, 2), (0, 1)]):     # ray axis a, picture axes p, q
        pc = np.floor(g[:, [p, q]]).astype(int)
        pix = pc[:, None, :] + OFF[None, :, :]
        d2 = ((pix + 0.5 - g[:, None, [p, q]]) ** 2).sum(2)
        rr = (r / VOXEL)[:, None] ** 2
        h = np.sqrt(np.clip(rr - d2, 0, None))
        lo = np.ceil(g[:, None, a] - h - 0.5).astype(int)
        hi = np.floor(g[:, None, a] + h - 0.5).astype(int)
        ok = (d2 <= rr) & (lo <= hi) & (pix >= 0).all(2) & (pix < N).all(2)
        pj, pk, lo, hi = pix[..., 0][ok], pix[..., 1][ok], lo[ok], hi[ok]
        first = np.full((N, N), N, dtype=np.int32); np.minimum.at(first, (pj, pk), lo)
        last = np.full((N, N), -1, dtype=np.int32); np.maximum.at(last, (pj, pk), hi)
        hit = last >= 0
        out[2 * a][hit] = first[hit]
        out[2 * a + 1][hit] = (N - 1 - last)[hit]
    return out


def make_one(pdb_path):
    """Read, turn, shrink if needed, centre in the cube, make the 6 maps. Returns (maps, info dict)."""
    xyz, r = read_atoms(pdb_path)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    R, vals = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    size = hi - lo                                            # lengths along x, y, z (atom balls included)
    scale = min(1.0, FIT / size.max())                        # 1.0 unless longer than 188 A
    R, r, lo, hi = R * scale, r * scale, lo * scale, hi * scale   # even shrink, atom sizes too
    shift = N * VOXEL / 2 - (lo + hi) / 2                     # box middle -> cube middle
    mp = depth_maps((R + shift) / VOXEL, r)
    info = {"n_atoms": len(xyz),
            "size_x_A": round(size[0], 1), "size_y_A": round(size[1], 1), "size_z_A": round(size[2], 1),
            "scale": round(scale, 5),
            "eig1": round(vals[0], 2), "eig2": round(vals[1], 2), "eig3": round(vals[2], 2),
            "min_depth": int(mp[mp >= 0].min()) if (mp >= 0).any() else -1}
    return mp, info


def find_file(name):
    for s in SPLITS:
        hits = sorted((GO_DIR / s).glob(f"{name}*.pdb"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no file starting with {name} in {GO_DIR}")


def run_one(name):
    """Step 1: one chain, print its numbers and show the 6 maps. Saves nothing."""
    p = find_file(name)
    t = time.time()
    mp, info = make_one(p)
    print(f"{p.parent.name}/{p.name}  ({time.time() - t:.2f} s)")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"  maps shape {mp.shape}, dtype {mp.dtype}; pixels that hit the protein per map:",
          [int((m >= 0).sum()) for m in mp])
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
    for i, (m, nm) in enumerate(zip(mp, MAP_NAMES)):
        a = ax[i % 2, i // 2]
        m = m.astype(float); m[m == MISS] = np.nan            # misses drawn white
        im = a.imshow(m.T, origin="lower", cmap="viridis_r", interpolation="nearest")
        a.set_title(nm); fig.colorbar(im, ax=a, shrink=.7)
    fig.suptitle(f"{p.stem}: 6 maps of {N} x {N}, scale {info['scale']}. Yellow = close, purple = far, white = miss")
    fig.tight_layout(); plt.show()
    return mp, info


def run_all(time_limit=None):
    """Step 2: every chain, saved in chunks of 100 per split. Resumable."""
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    jobs = []                                                 # (split, chunk number, files)
    for s in SPLITS:
        files = sorted((GO_DIR / s).glob("*.pdb"))
        for c in range(0, len(files), PER_CHUNK):
            jobs.append((s, c // PER_CHUNK, files[c:c + PER_CHUNK]))
    todo = [j for j in jobs if not (CHUNKS / f"{j[0]}_{j[1]:04d}.csv").exists()]
    print(f"{sum(len(j[2]) for j in jobs):,} chains -> {len(jobs)} chunks. Cube {N}^3 at {VOXEL} A. "
          f"Done already: {len(jobs) - len(todo)}, to do: {len(todo)}")

    for k, (s, c, files) in enumerate(todo):
        if time_limit and time.time() - t0 > time_limit:
            print("Time limit reached: re-run to continue."); break
        name = f"{s}_{c:04d}"
        maps, rows = [], []
        for p in files:
            row = {"file": p.name, "chain": p.stem.rsplit("_", 1)[0], "split": s, "chunk_file": name + ".npz"}
            try:
                mp, info = make_one(p)
            except Exception as e:
                row["status"] = f"skipped: {e}"; rows.append(row); continue
            row.update(status="ok", position=len(maps), **info)
            maps.append(mp); rows.append(row)
        arr = np.stack(maps) if maps else np.zeros((0, 6, N, N), np.int16)
        np.savez_compressed(CHUNKS / f"{name}.npz", maps=arr)
        with open(CHUNKS / f"{name}.csv", "w", newline="") as f:   # written last = chunk finished
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(x for r_ in rows for x in r_)))
            w.writeheader(); w.writerows(rows)
        if k % 10 == 0 or k == len(todo) - 1:
            print(f"chunk {name}: {len(maps)} chains, {k + 1}/{len(todo)} done, {time.time() - t0:.0f} s")

    done = sorted(CHUNKS.glob("*.csv"))
    allrows = [x for p in done for x in csv.DictReader(open(p, newline=""))]
    cols = list(dict.fromkeys(k for x in allrows for k in x))
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(allrows)
    ok = [x for x in allrows if x["status"] == "ok"]
    shrunk = sum(float(x["scale"]) < 1 for x in ok)
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    print(f"\nChunks done {len(done)}/{len(jobs)}. Chains with maps: {len(ok):,} "
          f"(shrunk: {shrunk}). Skipped: {len(allrows) - len(ok)}. Disk: {gb:.2f} GB.")
    for x in allrows:
        if x["status"] != "ok": print("  ", x["split"], x["file"], x["status"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1] if len(args) > i + 1 else "154L-A_1")
    elif "--all" in args:
        nums = [a for a in args if not a.startswith("-")]
        run_all(float(nums[0]) if nums else None)
    else:
        print(__doc__)
