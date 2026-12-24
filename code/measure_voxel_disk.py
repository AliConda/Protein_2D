"""
voxel_size_probe.py - MEASURE ONLY. Voxelise a sample of real GO-benchmark chains at
box resolutions 192, 96, 64 over the SAME 192 A box, reusing the orientation / scaling /
centring logic of code/build_depth_maps_192.py so the geometry matches exactly.

Writes nothing into the project; sample .npz files go to the scratchpad.
"""
import sys, time, json, io
from pathlib import Path
import numpy as np

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
sys.path.insert(0, str(ROOT / "code"))
from box_size_check import read_atoms
from build_depth_maps_192 import rotate, N as N_DEPTH, VOXEL as V_DEPTH, GAP, FIT

GO_DIR = ROOT / "data" / "raw" / "GeneOntology"
BOX_A = 192.0                      # same physical box as the depth maps
RESOLUTIONS = [192, 96, 64]        # -> 1, 2, 3 A voxels
N_SAMPLE = 50
SCRATCH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")


def oriented_atoms(pdb_path):
    """Exactly the geometry of build_depth_maps_192.make_one: read, PCA turn,
    shrink to fit 188 A, centre in the 192 A box. Returns centres (A, 0..192) and radii (A)."""
    xyz, r = read_atoms(pdb_path)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    R, vals = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    size = hi - lo
    scale = min(1.0, FIT / size.max())
    R, r, lo, hi = R * scale, r * scale, lo * scale, hi * scale
    shift = N_DEPTH * V_DEPTH / 2 - (lo + hi) / 2
    return R + shift, r, len(xyz), scale


def voxelise(centres, radii, n):
    """Solid occupancy grid, n^3 bool. Voxel k spans [k*v, (k+1)*v), centre (k+0.5)*v."""
    v = BOX_A / n
    g = np.zeros((n, n, n), dtype=bool)
    c = centres / v                                   # atom centres in voxel units
    rr = radii / v                                    # radii in voxel units
    pad = int(np.ceil(rr.max()))
    for i in range(len(c)):
        ci, ri = c[i], rr[i]
        lo = np.maximum(np.floor(ci - ri).astype(int), 0)
        hi = np.minimum(np.ceil(ci + ri).astype(int) + 1, n)
        if np.any(lo >= hi):
            continue
        ax = [np.arange(lo[d], hi[d]) + 0.5 - ci[d] for d in range(3)]
        d2 = (ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2)
        sub = g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        np.logical_or(sub, d2 <= ri * ri, out=sub)
    return g


def nbytes_npz(arr):
    buf = io.BytesIO()
    np.savez_compressed(buf, a=arr)
    return buf.getbuffer().nbytes


def main():
    files = []
    for s in ["train", "valid", "test"]:
        files += sorted((GO_DIR / s).glob("*.pdb"))
    rng = np.random.default_rng(0)
    pick = [files[i] for i in rng.choice(len(files), N_SAMPLE, replace=False)]
    print(f"{len(files):,} chain files found; measuring {len(pick)} at random (seed 0)\n")

    rows = []
    t0 = time.time()
    for k, p in enumerate(pick):
        try:
            centres, radii, n_atoms, scale = oriented_atoms(p)
        except Exception as e:
            print(f"  skip {p.name}: {e}")
            continue
        row = {"chain": p.stem, "n_atoms": n_atoms, "scale": round(scale, 4)}
        for n in RESOLUTIONS:
            t = time.time()
            g = voxelise(centres, radii, n)
            occ = int(g.sum())
            row[f"occ_{n}"] = occ
            row[f"frac_{n}"] = occ / g.size
            row[f"npz_float16_{n}"] = nbytes_npz(g.astype(np.float16))
            row[f"npz_uint8_{n}"] = nbytes_npz(g.astype(np.uint8))
            row[f"npz_bits_{n}"] = nbytes_npz(np.packbits(g.reshape(-1)))
            row[f"sec_{n}"] = time.time() - t
        rows.append(row)
        if k % 10 == 0:
            print(f"  {k + 1}/{len(pick)}  {p.stem}  atoms {n_atoms}  "
                  f"occ192 {row['frac_192'] * 100:.2f}%  ({time.time() - t0:.0f} s)")

    out = SCRATCH / "voxel_size_probe.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {out}")

    print(f"\n{'res':>5} {'voxel':>6} {'mean occ %':>11} {'dense uint8':>12} {'bitpacked':>10} "
          f"{'npz u8 mean':>12} {'npz u8 worst':>13} {'npz bits mean':>14} {'sparse idx mean':>16} {'sec/chain':>10}")
    summary = {}
    for n in RESOLUTIONS:
        occ = np.array([r[f"frac_{n}"] for r in rows])
        cnt = np.array([r[f"occ_{n}"] for r in rows])
        u8 = np.array([r[f"npz_uint8_{n}"] for r in rows], float)
        bits = np.array([r[f"npz_bits_{n}"] for r in rows], float)
        sparse = cnt * 4.0            # int32 flat index per occupied voxel (uncompressed sparse)
        sec = np.mean([r[f"sec_{n}"] for r in rows])
        dense = n ** 3
        summary[n] = dict(voxel_A=BOX_A / n, mean_occ=occ.mean(), max_occ=occ.max(),
                          dense_uint8=dense, bitpacked=dense / 8,
                          npz_u8_mean=u8.mean(), npz_u8_max=u8.max(),
                          npz_bits_mean=bits.mean(), npz_bits_max=bits.max(),
                          sparse_mean=sparse.mean(), sparse_max=sparse.max(),
                          occ_mean_voxels=cnt.mean(), occ_max_voxels=cnt.max(),
                          sec_per_chain=sec)
        print(f"{n:>5} {BOX_A/n:>5.0f}A {occ.mean()*100:>10.2f}% {dense/1e6:>10.1f}MB "
              f"{dense/8/1e6:>8.1f}MB {u8.mean()/1e6:>10.2f}MB {u8.max()/1e6:>11.2f}MB "
              f"{bits.mean()/1e6:>12.2f}MB {sparse.mean()/1e6:>14.2f}MB {sec:>9.2f}s")

    (SCRATCH / "voxel_size_summary.json").write_text(json.dumps(summary, indent=1, default=float))

    # extrapolate to the whole dataset
    n_all = 29898 + 3322 + 3415
    print(f"\nWhole dataset ({n_all:,} chains incl. valid+test), GB on disk:")
    print(f"{'res':>5} {'dense uint8':>12} {'bitpacked':>11} {'npz uint8':>11} {'npz bitpack':>12} {'sparse int32':>13}")
    for n in RESOLUTIONS:
        s = summary[n]
        print(f"{n:>5} {n_all*s['dense_uint8']/1e9:>10.1f}GB {n_all*s['bitpacked']/1e9:>9.1f}GB "
              f"{n_all*s['npz_u8_mean']/1e9:>9.1f}GB {n_all*s['npz_bits_mean']/1e9:>10.1f}GB "
              f"{n_all*s['sparse_mean']/1e9:>11.1f}GB")

    # how much detail survives vs the depth maps
    print(f"\nDepth maps for comparison: 6 x 192 x 192 int16 = {6*192*192*2/1e6:.2f} MB/chain dense, "
          f"{6*192*192:,} numbers per chain.")
    for n in RESOLUTIONS:
        print(f"  res {n}: {n**3:,} voxels per chain, of which {summary[n]['occ_mean_voxels']:,.0f} "
              f"occupied on average ({summary[n]['mean_occ']*100:.2f}%).")


if __name__ == "__main__":
    main()
