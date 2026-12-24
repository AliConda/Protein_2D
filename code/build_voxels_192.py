"""
build_voxels_192.py  -  the matched 3D voxel control for the GO benchmark proteins
(agreed with the author 2026-12-18, after the feasibility measurement)

Why this exists
---------------
A reviewer asks whether the six depth maps are really worth anything against a plain full 3D
voxel grid. This builds that control: the SAME chains, the SAME PCA orientation, the SAME
192 A box, the SAME splits, but kept as a solid 3D occupancy grid instead of being flattened
to six 2D pictures.

The geometry is not re-derived here. rotate(), FIT, GAP and the shrink/centre arithmetic are
imported from build_depth_maps_192.py, and the atoms come from box_size_check.read_atoms(),
so a chain lands in exactly the same place in the box as it does in its depth maps.

What a voxel holds
------------------
One bit: 1 if the centre of that voxel falls inside any heavy atom's van der Waals ball
(radii from box_size_check.RADII), 0 otherwise. No hydrophobicity channel - the author asked for a
plain binary occupancy grid, as the clean control.

Grid: 192 x 192 x 192 voxels of 1.0 A, the same box as data/depth_maps_192.

Storage (in data/voxels_192/)
----------------------------
A protein fills about 0.3 % of the box, so a raw grid (7.1 MB a chain, 259 GB for the set)
is not on. Each grid is bit-packed with np.packbits (884,736 bytes) and the chunk is then
written with savez_compressed, which brings it to about 9 KB a chain, 0.33 GB for the set.

  chunks/<split>_NNNN.npz : up to 100 chains each, array "voxels" shape (n, 884736) uint8,
                            each row the bit-packed 192^3 grid (C order, unpack with
                            np.unpackbits(row).reshape(192, 192, 192))
  chunks/<split>_NNNN.csv : which chain sits at which position in that chunk
  index.csv               : all chunk tables together
Resumable: chunks already on disk are skipped. The chunk .csv is written last, so a chunk
that was interrupted is simply redone.

Use
----------------------
  Step 1, one chain, prints its numbers and three slices through the middle, saves nothing:
    python "code/build_voxels_192.py" --one 154L-A_1
  Step 2, all chains (several minutes on 10 workers; re-run to continue):
    python "code/build_voxels_192.py" --all
    python "code/build_voxels_192.py" --all --workers 10
  Step 3, check it lines up with the depth maps chain for chain:
    python "code/build_voxels_192.py" --verify
"""
import sys, csv, time, os
os.environ.setdefault("MPLBACKEND", "Agg")     # never open a window: figures are saved to file
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_size_check import read_atoms
from build_depth_maps_192 import rotate, N, VOXEL, GAP, FIT, PER_CHUNK, SPLITS, GO_DIR

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
OUT = ROOT / "data" / "voxels_192"
CHUNKS = OUT / "chunks"
DEPTH_INDEX = ROOT / "data" / "depth_maps_192" / "index.csv"
PACKED_BYTES = N * N * N // 8                  # 884,736


def place(pdb_path):
    """Read, PCA turn, shrink to fit, centre in the box - exactly build_depth_maps_192.make_one.
    Returns (centres in A within 0..192, radii in A, n_atoms, scale)."""
    xyz, r = read_atoms(pdb_path)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    R, vals = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    size = hi - lo
    scale = min(1.0, FIT / size.max())
    R, r, lo, hi = R * scale, r * scale, lo * scale, hi * scale
    shift = N * VOXEL / 2 - (lo + hi) / 2
    return R + shift, r, len(xyz), scale, size, vals


def voxelise(centres, radii):
    """Solid occupancy grid, (N, N, N) bool. Voxel k spans [k, k+1) A, its centre is k + 0.5."""
    g = np.zeros((N, N, N), dtype=bool)
    c = centres / VOXEL
    rr = radii / VOXEL
    for i in range(len(c)):
        ci, ri = c[i], rr[i]
        lo = np.maximum(np.floor(ci - ri).astype(int), 0)
        hi = np.minimum(np.ceil(ci + ri).astype(int) + 1, N)
        if np.any(lo >= hi):
            continue                                   # atom entirely outside the box (cannot happen
                                                       # after the shrink, but kept for safety)
        a0 = np.arange(lo[0], hi[0]) + 0.5 - ci[0]
        a1 = np.arange(lo[1], hi[1]) + 0.5 - ci[1]
        a2 = np.arange(lo[2], hi[2]) + 0.5 - ci[2]
        d2 = a0[:, None, None] ** 2 + a1[None, :, None] ** 2 + a2[None, None, :] ** 2
        sub = g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        np.logical_or(sub, d2 <= ri * ri, out=sub)
    return g


def make_one(pdb_path):
    """Returns (bit-packed grid (884736,) uint8, info dict)."""
    centres, radii, n_atoms, scale, size, vals = place(pdb_path)
    g = voxelise(centres, radii)
    occ = int(g.sum())
    info = {"n_atoms": n_atoms,
            "size_x_A": round(size[0], 1), "size_y_A": round(size[1], 1), "size_z_A": round(size[2], 1),
            "scale": round(scale, 5),
            "eig1": round(vals[0], 2), "eig2": round(vals[1], 2), "eig3": round(vals[2], 2),
            "occupied": occ, "occupied_frac": round(occ / g.size, 6)}
    return np.packbits(g.reshape(-1)), info


def unpack(row):
    """One stored row back to a (192, 192, 192) uint8 grid."""
    return np.unpackbits(np.asarray(row, np.uint8)).reshape(N, N, N)


# ---------------------------------------------------------------- step 1: one chain
def find_file(name):
    for s in SPLITS:
        hits = sorted((GO_DIR / s).glob(f"{name}*.pdb"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no file starting with {name} in {GO_DIR}")


def run_one(name):
    p = find_file(name)
    t = time.time()
    packed, info = make_one(p)
    dt = time.time() - t
    g = unpack(packed)
    print(f"{p.parent.name}/{p.name}  ({dt:.2f} s)")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"  grid {g.shape} {g.dtype}; packed {packed.nbytes:,} bytes; "
          f"voxels per atom {info['occupied'] / info['n_atoms']:.2f}")
    import io
    buf = io.BytesIO(); np.savez_compressed(buf, voxels=packed[None])
    print(f"  compressed on disk: {buf.getbuffer().nbytes / 1024:.1f} KB for this chain")
    # Headless only: never open a window on the machine this runs on. Agg is forced before pyplot
    # is imported and the figure is written to a file, not shown.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return packed, info
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
    for a, (axis, nm) in zip(ax, [(0, "x"), (1, "y"), (2, "z")]):
        a.imshow(g.sum(axis=axis).T, origin="lower", cmap="viridis", interpolation="nearest")
        a.set_title(f"looking down {nm} (voxels summed)")
    fig.suptitle(f"{p.stem}: 192^3 occupancy grid, {info['occupied']:,} filled voxels "
                 f"({info['occupied_frac'] * 100:.2f} % of the box), scale {info['scale']}")
    fig.tight_layout()
    png = OUT / f"preview_{p.stem}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"  picture written to {png}")
    return packed, info


# ---------------------------------------------------------------- step 2: all chains
def jobs():
    out = []
    for s in SPLITS:
        files = sorted((GO_DIR / s).glob("*.pdb"))
        for c in range(0, len(files), PER_CHUNK):
            out.append((s, c // PER_CHUNK, files[c:c + PER_CHUNK]))
    return out


def do_chunk(job):
    """One chunk, in its own process. Writes the .npz then the .csv (the .csv marks it finished)."""
    s, c, files = job
    name = f"{s}_{c:04d}"
    packed, rows = [], []
    for p in files:
        row = {"file": p.name, "chain": p.stem.rsplit("_", 1)[0], "split": s, "chunk_file": name + ".npz"}
        try:
            arr, info = make_one(p)
        except Exception as e:
            row["status"] = f"skipped: {e}"; rows.append(row); continue
        row.update(status="ok", position=len(packed), **info)
        packed.append(arr); rows.append(row)
    arr = np.stack(packed) if packed else np.zeros((0, PACKED_BYTES), np.uint8)
    np.savez_compressed(CHUNKS / f"{name}.npz", voxels=arr)
    with open(CHUNKS / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(x for r in rows for x in r)))
        w.writeheader(); w.writerows(rows)
    return name, len(packed), len(rows) - len(packed)


def write_index():
    done = sorted(CHUNKS.glob("*.csv"))
    allrows = [x for p in done for x in csv.DictReader(open(p, newline=""))]
    cols = list(dict.fromkeys(k for x in allrows for k in x))
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(allrows)
    return allrows, len(done)


def run_all(workers=10, time_limit=None):
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs()
    todo = [j for j in all_jobs if not (CHUNKS / f"{j[0]}_{j[1]:04d}.csv").exists()]
    print(f"{sum(len(j[2]) for j in all_jobs):,} chains -> {len(all_jobs)} chunks. "
          f"Box {N}^3 at {VOXEL} A, binary occupancy, bit-packed + compressed.\n"
          f"Done already: {len(all_jobs) - len(todo)}, to do: {len(todo)}, on {workers} worker processes.")
    if todo:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for k, (name, n_ok, n_bad) in enumerate(pool.imap_unordered(do_chunk, todo)):
                if k % 10 == 0 or k == len(todo) - 1:
                    el = time.time() - t0
                    print(f"  {k + 1}/{len(todo)} chunks ({name}: {n_ok} ok, {n_bad} skipped), "
                          f"{el / 60:.1f} min, about {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min left")
                if time_limit and time.time() - t0 > time_limit:
                    print("  Time limit reached: re-run to continue."); break

    allrows, n_done = write_index()
    ok = [x for x in allrows if x["status"] == "ok"]
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    occ = np.array([float(x["occupied"]) for x in ok])
    print(f"\nChunks done {n_done}/{len(all_jobs)}. Chains with a grid: {len(ok):,}. "
          f"Skipped: {len(allrows) - len(ok)}. Disk: {gb:.2f} GB ({gb * 1e9 / max(len(ok), 1) / 1024:.1f} KB a chain).")
    print(f"Filled voxels a chain: mean {occ.mean():,.0f}, median {np.median(occ):,.0f}, "
          f"max {occ.max():,.0f} ({occ.max() / N ** 3 * 100:.2f} % of the box).")
    shrunk = sum(float(x["scale"]) < 1 for x in ok)
    print(f"Chains shrunk to fit: {shrunk}.  Total {(time.time() - t0) / 60:.1f} min.")
    for x in allrows:
        if x["status"] != "ok":
            print("  ", x["split"], x["file"], x["status"])


# ---------------------------------------------------------------- step 3: verify against the maps
def verify():
    """The control is only matched if it holds the same chains, in the same splits, in the same
    order as data/depth_maps_192. Also re-checks one chain's grid against its depth maps:
    the first filled voxel along a ray must agree with that ray's stored depth."""
    import pandas as pd
    vi = pd.read_csv(OUT / "index.csv")
    vi = vi[vi.status == "ok"].reset_index(drop=True)
    di = pd.read_csv(DEPTH_INDEX)
    di = di[di.status == "ok"].reset_index(drop=True)
    print(f"voxels_192: {len(vi):,} chains     depth_maps_192: {len(di):,} chains")
    same_set = set(vi.chain) == set(di.chain)
    same_order = len(vi) == len(di) and (vi.chain.values == di.chain.values).all()
    print(f"Same chains: {same_set}.  Same order: {same_order}.")
    if not same_set:
        print("  only in voxels:", sorted(set(vi.chain) - set(di.chain))[:10])
        print("  only in depth :", sorted(set(di.chain) - set(vi.chain))[:10])
    for s in SPLITS:
        print(f"  {s:6} voxels {int((vi.split == s).sum()):6,}   depth {int((di.split == s).sum()):6,}")
    bad = (vi.scale.values != di.scale.values).sum() if same_order else -1
    print(f"Chains whose shrink factor differs from the depth build: {bad} (must be 0).")

    # geometry cross-check on a handful of chains
    print("\nRay check (first filled voxel along each axis vs the stored depth map):")
    for i in [0, len(vi) // 2, len(vi) - 1]:
        row = vi.iloc[i]
        g = unpack(np.load(CHUNKS / row.chunk_file)["voxels"][int(row.position)])
        drow = di.iloc[i]
        mp = np.load(ROOT / "data" / "depth_maps_192" / "chunks" / drow.chunk_file)["maps"][int(drow.position)]
        msg = []
        for a, (p, q) in enumerate([(1, 2), (0, 2), (0, 1)]):
            idx = np.argmax(g.any(axis=tuple(x for x in range(3) if x != a)) > 0) if g.any() else -1
            first_voxel = np.moveaxis(g, a, 0)
            hit = first_voxel.any(axis=0)
            first = np.where(hit, first_voxel.argmax(axis=0), -1)
            last = np.where(hit, N - 1 - first_voxel[::-1].argmax(axis=0), -1)
            d_minus, d_plus = mp[2 * a], mp[2 * a + 1]
            both = hit & (d_minus >= 0)
            agree_m = np.abs(first[both].astype(int) - d_minus[both].astype(int))
            agree_p = np.abs((N - 1 - last[both]).astype(int) - d_plus[both].astype(int))
            msg.append(f"axis {a}: {both.sum():,} shared rays, |diff| from minus side "
                       f"mean {agree_m.mean():.2f} max {agree_m.max()}, plus side "
                       f"mean {agree_p.mean():.2f} max {agree_p.max()}")
        print(f"  {row.chain}:")
        for m in msg:
            print(f"    {m}")
    print("\nA small difference is expected and correct: the depth maps mark a pixel from the atom's\n"
          "true sphere surface (sub-voxel), while a voxel is filled only if its CENTRE is inside the\n"
          "atom. The two agree to within about one voxel; a large or one-sided difference would mean\n"
          "the orientation or centring has drifted apart.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1] if len(args) > i + 1 else "154L-A_1")
    elif "--all" in args:
        w = int(args[args.index("--workers") + 1]) if "--workers" in args else 10
        nums = [a for a in args if a.replace(".", "").isdigit()]
        run_all(workers=w, time_limit=float(nums[0]) if nums and "--workers" not in args else None)
    elif "--verify" in args:
        verify()
    else:
        print(__doc__)
