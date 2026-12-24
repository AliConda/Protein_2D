"""
build_depth_maps_scaled.py  -  Nov3D maps with per-protein ray spacing

A copy of build_depth_maps_192.py (that file is NOT changed, and data/depth_maps_192 is
left untouched). Same chains, same labels, same splits, same geometry rules.

The one change: the rays are no longer 1 A apart for every protein. Each map is still
192 x 192 pixels, but the distance between neighbouring rays is chosen per protein so
that the protein fills its own map. A small protein is therefore measured with fine rays
and a big one with coarse rays, and 192 x 192 pixels are used in both cases instead of
~5% of them.

  spacing (A per pixel) = longest side of the turned protein / 188
      188 = 192 pixels minus a 2-pixel gap kept at each wall.
  spacing is never allowed below SPACING_MIN = 0.25 A. A protein shorter than 47 A
      keeps 0.25 A rays and simply does not fill the whole map. Reason: real structure
      coordinates are not accurate to better than a few tenths of an angstrom, so rays
      finer than that would be measuring noise rather than shape.
  There is no upper limit and no shrinking any more: the biggest chain (773 A) just gets
      4.1 A rays, so nothing is cut off and nothing has to be squashed.

Absolute size is not lost: every chain's spacing is written in the table, as column
spacing_A, so the network can be given it as an extra input (the maps say the shape,
the spacing says how big it really is).

Depth values are in pixels, as before: 0..191 = empty pixels before the ray hits the
protein, -1 = the ray missed. One pixel is spacing_A angstroms for that chain.

Everything else is unchanged from build_depth_maps_192.py: same reader (two-letter chain
IDs handled, hydrogens and water skipped), atoms as balls (C 1.7, N 1.55, O 1.52, S 1.8 A),
centre, PCA turn with x longest and the same sign rule, no mirroring, middle of the
protein's box at the middle of the cube, rays inward from the 6 faces.

Maps (each 192 x 192, int16):
    0 x_from_minus  1 x_from_plus   (pixels [y, z])
    2 y_from_minus  3 y_from_plus   (pixels [x, z])
    4 z_from_minus  5 z_from_plus   (pixels [x, y])

Storage (in data/depth_maps_scaled/):
  chunks/<split>_NNNN.npz : up to 100 chains each, array "maps" shape (n, 6, 192, 192) int16
  chunks/<split>_NNNN.csv : which chain sits at which position in that chunk, + spacing_A
  index.csv               : all chunk tables together
Resumable: chunks already on disk are skipped.

Jupyter, step 1 (one chain + picture):
  %run "code/build_depth_maps_scaled.py" --one 154L-A_1
Jupyter, step 2 (all chains; optional time limit in seconds, re-run to continue):
  %run "code/build_depth_maps_scaled.py" --all
  %run "code/build_depth_maps_scaled.py" --all 3600
"""
import sys, csv, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_size_check import read_atoms          # the reader already fixed for the benchmark files

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
OUT = ROOT / "data" / "depth_maps_scaled"
CHUNKS = OUT / "chunks"
SPLITS = ["train", "valid", "test"]

N = 192                                        # map side in pixels
GAP = 2                                        # empty pixels kept at each wall
FILL = N - 2 * GAP                             # 188 pixels the protein is made to span
SPACING_MIN = 0.25                             # A per pixel; finest rays allowed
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


def depth_maps(g, r):
    """g = atom centres in pixel units (map runs 0..N, pixel i has centre i + 0.5),
    r = atom radii in pixel units. Returns (6, N, N) int16.
    Same method as the original; only the window of pixels looked at around each atom is
    now worked out from the radii instead of being fixed at 3, because a fine-ray protein
    has atoms many pixels wide."""
    rad = int(np.ceil(r.max())) + 1
    off = np.array([(a, b) for a in range(-rad, rad + 1) for b in range(-rad, rad + 1)])
    out = np.full((6, N, N), MISS, dtype=np.int16)
    for a, (p, q) in enumerate([(1, 2), (0, 2), (0, 1)]):     # ray axis a, picture axes p, q
        pc = np.floor(g[:, [p, q]]).astype(int)
        pix = pc[:, None, :] + off[None, :, :]
        d2 = ((pix + 0.5 - g[:, None, [p, q]]) ** 2).sum(2)
        rr = r[:, None] ** 2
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
    """Read, turn, pick the ray spacing, centre in the map, make the 6 maps.
    Returns (maps, info dict)."""
    xyz, r = read_atoms(pdb_path)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    R, vals = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    size = hi - lo                                            # lengths along x, y, z (atom balls included)
    spacing = max(SPACING_MIN, size.max() / FILL)              # A per pixel for this chain
    Rp, rp = R / spacing, r / spacing                          # everything in pixel units
    lop, hip = lo / spacing, hi / spacing
    shift = N / 2 - (lop + hip) / 2                            # box middle -> map middle
    mp = depth_maps(Rp + shift, rp)
    filled = float((mp >= 0).mean())
    info = {"n_atoms": len(xyz),
            "size_x_A": round(size[0], 1), "size_y_A": round(size[1], 1), "size_z_A": round(size[2], 1),
            "spacing_A": round(spacing, 5),
            "at_min_spacing": int(spacing == SPACING_MIN),
            "span_px": int(round(size.max() / spacing)),
            "filled_frac": round(filled, 4),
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
    fig.suptitle(f"{p.stem}: 6 maps of {N} x {N}, {info['spacing_A']} A per pixel. "
                 f"Yellow = close, purple = far, white = miss")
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
    print(f"{sum(len(j[2]) for j in jobs):,} chains -> {len(jobs)} chunks. Maps {N} x {N}, "
          f"ray spacing per protein (never finer than {SPACING_MIN} A). "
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
    at_min = sum(int(x["at_min_spacing"]) for x in ok)
    sp = sorted(float(x["spacing_A"]) for x in ok)
    fill = sorted(float(x["filled_frac"]) for x in ok)
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    print(f"\nChunks done {len(done)}/{len(jobs)}. Chains with maps: {len(ok):,}. "
          f"Skipped: {len(allrows) - len(ok)}. Disk: {gb:.2f} GB.")
    if ok:
        print(f"Ray spacing A/pixel: min {sp[0]:.3f}, median {sp[len(sp)//2]:.3f}, max {sp[-1]:.3f}; "
              f"{at_min} chains too small to fill the map at {SPACING_MIN} A.")
        print(f"Share of map pixels hitting the protein: median {fill[len(fill)//2]:.3f} "
              f"(was about 0.05 with the fixed 192 A box).")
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
