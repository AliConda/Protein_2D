"""
build_depth_hydro_192.py  -  the hydrophobicity companion to data/depth_maps_192

WHY
  The Nov3D depth maps say, for each of 6 directions, how far the protein's surface is from
  the wall. They say nothing about what that surface is MADE OF. A membrane protein has a
  greasy band round its middle where it sits in the fatty membrane; a protein floating in the
  watery inside of the cell is water-loving all over. This script writes, for every ray, the
  Kyte-Doolittle hydrophobicity of the amino acid that the ray hit, so the network sees both
  "how far away the surface is" and "how greasy it is there".

WHAT IT MAKES
  One hydrophobicity map per depth map: same 6 directions, same 192 x 192 pixels, same chains,
  same chunk files, same positions inside them. The geometry is NOT recomputed differently and
  nothing about the depth values changes: this build reads the same PDB files with the same
  reader, uses the same centre + PCA turn, the same shrink-to-fit and the same ray casting as
  code/build_depth_maps_192.py, and casts exactly the same rays. The only new thing it works
  out is WHICH ATOM each ray stopped on, and it writes that atom's residue hydrophobicity.

      data/depth_maps_192        pixel = empty voxels before the ray hits the protein, -1 = miss
      data/depth_maps_192_hydro  pixel = Kyte-Doolittle value of the residue the ray hit, -1 = miss

  data/depth_maps_192 is opened READ ONLY, and only to check this build against it (see below).
  It is never written to, so the numbers already measured on it (CC Fmax 0.3466, MF 0.3259)
  stay comparable.

THE VALUE
  Kyte-Doolittle, from the three-letter residue name already on the ATOM line of the atom that
  stopped the ray, so every atom of one residue carries the same number (ILE +4.5 greasiest,
  ARG -4.5 most water-loving). Modified amino acids such as MSE take the value of the ordinary
  amino acid they are a copy of (MSE -> MET). The table, the parent list and the reasoning are
  in code/hydrophobicity.py - the same file the projection build used, nothing re-decided here.

  Stored RAW. The division by 4.5 that brings it into -1 to +1, matching the depth channel's
  division by 192, happens in the training script, so the scaling can be changed without
  rebuilding the folder.

MISSES, AND ATOMS WITH NO VALUE  (the author's call, 18 Dec)
  A ray that hits nothing stores -1, the same background the depth channel uses, and the
  training script keeps that -1 as -1 instead of dividing it, so the two channels mark empty
  space the same way.
  The depth reader keeps every heavy non-water atom, ligands and metals included, so a ray can
  stop on an atom that is not part of any amino acid (a ligand, a metal, UNK). Those have no
  Kyte-Doolittle value and are never given a made-up one such as 0, which would read as "mildly
  water-loving" and is a lie; they store the same -1 as a miss. The depth value of that ray is
  untouched. index.csv counts them per chain (columns hit_rays, no_value_rays, pct_no_value).

HOW IT IS CHECKED
  Every chain's depth maps are rebuilt here as a by-product of finding the stopping atom, and
  compared pixel for pixel with the maps already stored in data/depth_maps_192. A chain whose
  depths do not match exactly is NOT written: it is recorded as an error. So if the build
  finishes clean, the hydrophobicity maps are known to describe exactly the rays of the
  existing depth maps.

DISK
  float16, same shape as the depth maps. About 1-2 GB, like data/depth_maps_192.

PROCESSOR ONLY: no GPU, no training, nothing from data/depth_maps_192 changed.

Jupyter, in order:
  Step 0, the table and one chain's numbers, writes nothing:
    %run "code/build_depth_hydro_192.py" --check
  Step 1, one chain with a picture, writes nothing:
    %run "code/build_depth_hydro_192.py" --one 154L-A_1
  Step 2, all chains (hours; stop and re-run whenever, it continues):
    %run "code/build_depth_hydro_192.py" --all
    %run "code/build_depth_hydro_192.py" --all 3600
"""
import sys, csv, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_size_check import _xyz, RADII, DEFAULT_RADIUS
from build_depth_maps_192 import (ROOT, GO_DIR, SPLITS, N, VOXEL, GAP, FIT, MISS, PER_CHUNK,
                                  MAP_NAMES, OFF, rotate, depth_maps)
from hydrophobicity import KD, KD_ALL, PARENT, KD_SCALE

DEPTH_OUT = ROOT / "data" / "depth_maps_192"             # read only, for the check
OUT = ROOT / "data" / "depth_maps_192_hydro"
CHUNKS = OUT / "chunks"

IDX_BASE = 1 << 20          # how the stopping atom is packed next to the depth; see depth_atom_maps
DEPTH_OFFSET = 8            # added to depths before packing so a negative depth still packs


# ------------------------------------------------------------------ the reader
def read_atoms_res(pdb_path):
    """read_atoms() from box_size_check, with the residue name of each atom as well.

    Same filtering, same column-shift fix, same radii, same order: returns
    (coords N x 3, radii N, res_names N). The build checks its depths against the stored
    data/depth_maps_192 for every chain, so any drift from the original reader would show up
    there as a mismatch and stop that chain being written."""
    coords, radii, names = [], [], []
    s = None
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                if s is None:
                    try:
                        _xyz(line, 0)
                        s = 0
                    except ValueError:
                        _xyz(line, 1)
                        s = 1
                if line[17:20] == "HOH":
                    continue
                el = line[76 + s:78 + s].strip().upper()
                if not el:
                    el = line[12:16].strip()[:1].upper()
                if el in ("H", "D"):
                    continue
                coords.append(_xyz(line, s))
                radii.append(RADII.get(el, DEFAULT_RADIUS))
                names.append(line[17 + s:20 + s].strip().upper())
    return (np.asarray(coords, dtype=float), np.asarray(radii, dtype=float),
            np.asarray(names, dtype=object))


# ------------------------------------------------------------------ rays, and what stopped them
def depth_atom_maps(g, r):
    """The same rays as depth_maps(), plus which atom stopped each one.

    Returns (maps (6, N, N) int16, atom (6, N, N) int32). atom = index into the atom table of
    the atom the ray stopped on, -1 where the ray missed.

    How: depth_maps() keeps, per pixel, the smallest entry voxel (np.minimum.at) and the
    largest exit voxel (np.maximum.at) over the atoms covering that pixel, and throws away
    which atom those came from. Here the atom index rides along in the low digits of the same
    number - key = (depth + 8) * 2^20 + index - so the same minimum/maximum picks out both the
    depth and the atom that owns it. The depth is then unpacked from the key, which is why
    these maps are arithmetically the same maps, not a second opinion."""
    n = len(g)
    if n >= IDX_BASE:
        raise ValueError(f"{n} atoms: more than the packing allows ({IDX_BASE})")
    out = np.full((6, N, N), MISS, dtype=np.int16)
    who = np.full((6, N, N), -1, dtype=np.int32)
    for a, (p, q) in enumerate([(1, 2), (0, 2), (0, 1)]):      # ray axis a, picture axes p, q
        pc = np.floor(g[:, [p, q]]).astype(int)
        pix = pc[:, None, :] + OFF[None, :, :]
        d2 = ((pix + 0.5 - g[:, None, [p, q]]) ** 2).sum(2)
        rr = (r / VOXEL)[:, None] ** 2
        h = np.sqrt(np.clip(rr - d2, 0, None))
        lo = np.ceil(g[:, None, a] - h - 0.5).astype(int)
        hi = np.floor(g[:, None, a] + h - 0.5).astype(int)
        ok = (d2 <= rr) & (lo <= hi) & (pix >= 0).all(2) & (pix < N).all(2)
        ai = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], lo.shape)
        pj, pk, lo, hi, ai = pix[..., 0][ok], pix[..., 1][ok], lo[ok], hi[ok], ai[ok]
        if len(lo) and (lo + DEPTH_OFFSET).min() < 0:
            raise ValueError("a ray enters further below the cube than the packing allows")

        # smallest entry voxel, and the atom it belongs to (ties: the earlier atom)
        kmin = np.full((N, N), (N + DEPTH_OFFSET) * IDX_BASE, dtype=np.int64)
        np.minimum.at(kmin, (pj, pk), (lo + DEPTH_OFFSET).astype(np.int64) * IDX_BASE + ai)
        first = (kmin // IDX_BASE).astype(np.int32) - DEPTH_OFFSET
        atom_first = (kmin % IDX_BASE).astype(np.int32)

        # largest exit voxel, and its atom (index stored upside down so ties go the same way)
        kmax = np.full((N, N), -1, dtype=np.int64)
        np.maximum.at(kmax, (pj, pk), (hi + DEPTH_OFFSET).astype(np.int64) * IDX_BASE
                      + (IDX_BASE - 1 - ai))
        last = np.where(kmax >= 0, (kmax // IDX_BASE).astype(np.int32) - DEPTH_OFFSET, -1)
        atom_last = (IDX_BASE - 1 - (kmax % IDX_BASE)).astype(np.int32)

        hit = last >= 0                                        # exactly the test depth_maps() makes
        out[2 * a][hit] = first[hit]
        out[2 * a + 1][hit] = (N - 1 - last)[hit]
        who[2 * a][hit] = atom_first[hit]
        who[2 * a + 1][hit] = atom_last[hit]
    return out, who


def hydro_of(res_names):
    """Kyte-Doolittle value per atom, and True where the residue name had one."""
    vals = np.full(len(res_names), MISS, dtype=np.float64)
    known = np.zeros(len(res_names), dtype=bool)
    for i, nm in enumerate(res_names):
        v = KD_ALL.get(str(nm).strip().upper())
        if v is not None:
            vals[i] = v
            known[i] = True
    return vals, known


def make_one(pdb_path):
    """Read, turn, shrink if needed, centre in the cube, cast the rays, write the residue
    hydrophobicity of the atom each ray stopped on. Returns (hydro (6, N, N) float16, depth, info)."""
    xyz, r, res = read_atoms_res(pdb_path)
    if len(xyz) < 3:
        raise ValueError("fewer than 3 atoms")
    R, vals = rotate(xyz)
    lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
    size = hi - lo
    scale = min(1.0, FIT / size.max())
    R, r, lo, hi = R * scale, r * scale, lo * scale, hi * scale
    shift = N * VOXEL / 2 - (lo + hi) / 2
    depth, who = depth_atom_maps((R + shift) / VOXEL, r)

    kd, known = hydro_of(res)
    hit = who >= 0
    hyd = np.full((6, N, N), float(MISS), dtype=np.float32)
    hyd[hit] = kd[who[hit]]                                    # unknown residues: kd is already -1
    no_val = int(hit.sum() - known[who[hit]].sum())
    unknown_names = sorted({str(nm) for nm, k in zip(res, known) if not k})

    info = {"n_atoms": len(xyz), "scale": round(scale, 5),
            "hit_rays": int(hit.sum()), "no_value_rays": no_val,
            "pct_no_value": round(100.0 * no_val / max(int(hit.sum()), 1), 4),
            "unknown_names": "|".join(unknown_names[:10]),
            "hydro_min": round(float(hyd[hit].min()), 2) if hit.any() else None,
            "hydro_max": round(float(hyd[hit].max()), 2) if hit.any() else None,
            "hydro_mean": round(float(hyd[hit].mean()), 4) if hit.any() else None}
    return hyd.astype(np.float16), depth, info


# ------------------------------------------------------------------ the check against the stored depths
def stored_depths(chunk_name):
    """The depth maps already on disk for one chunk, and its table. (array, rows)."""
    arr = np.load(DEPTH_OUT / "chunks" / f"{chunk_name}.npz")["maps"]
    rows = list(csv.DictReader(open(DEPTH_OUT / "chunks" / f"{chunk_name}.csv", newline="")))
    return arr, rows


def find_file(name):
    for s in SPLITS:
        hits = sorted((GO_DIR / s).glob(f"{name}*.pdb"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no file starting with {name} in {GO_DIR}")


def check(n_chains=8):
    """Step 0. Writes nothing, touches no GPU. Prints the table, then for a few real chains:
    the share of rays with no value, what the channel looks like, and - the point of it - that
    the depths worked out here are identical to the ones stored in data/depth_maps_192."""
    print(f"Kyte-Doolittle table: {len(KD)} standard amino acids, {len(PARENT)} modified ones "
          f"mapped to their parent, {len(KD_ALL)} names in all. Divisor at training: {KD_SCALE}.")
    print(f"Reading depth maps from {DEPTH_OUT} (read only). Writing nothing.\n")
    arr, rows = stored_depths("train_0000")
    ok = [r for r in rows if r["status"] == "ok"][:n_chains]
    print(f"{'chain':14} {'atoms':>7} {'hit rays':>9} {'no value':>9} {'KD min':>7} {'KD max':>7} "
          f"{'KD mean':>8} {'depths match':>13}")
    agree = True
    for r in ok:
        p = find_file(r["chain"])
        hyd, depth, info = make_one(p)
        same = bool((depth == arr[int(r["position"])]).all())
        agree &= same
        print(f"{r['chain']:14} {info['n_atoms']:7,} {info['hit_rays']:9,} "
              f"{info['no_value_rays']:9,} {info['hydro_min']:7} {info['hydro_max']:7} "
              f"{info['hydro_mean']:8} {str(same):>13}")
        if info["unknown_names"]:
            print(f"{'':14} residues with no table value: {info['unknown_names']}")
    print("\nAll depths identical to the stored maps." if agree else
          "\nA chain's depths DID NOT match the stored maps - stop and look.")
    hyd, depth, info = make_one(find_file(ok[0]["chain"]))
    h = hyd.astype(np.float32)
    print(f"\nOne chain's channel ({ok[0]['chain']}): {hyd.shape} {hyd.dtype}, "
          f"{(h == MISS).mean():.0%} of pixels are -1 (miss or no value).")
    print(f"At training (value / {KD_SCALE}, -1 kept as -1): hits run "
          f"{h[depth >= 0].min() / KD_SCALE:+.3f} to {h[depth >= 0].max() / KD_SCALE:+.3f}")


def run_one(name):
    """Step 1: one chain, its numbers, and the 6 maps drawn. Saves nothing."""
    p = find_file(name)
    t = time.time()
    hyd, depth, info = make_one(p)
    print(f"{p.parent.name}/{p.name}  ({time.time() - t:.2f} s)")
    for k, v in info.items():
        print(f"  {k}: {v}")
    try:
        arr, rows = stored_depths(f"{p.parent.name}_0000")
        row = next((r for r in rows if r["chain"] == p.stem.rsplit('_', 1)[0]), None)
        if row and row["status"] == "ok":
            print(f"  depths identical to data/depth_maps_192: "
                  f"{bool((depth == arr[int(row['position'])]).all())}")
    except FileNotFoundError:
        pass
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
    for i, (m, nm) in enumerate(zip(hyd.astype(np.float32), MAP_NAMES)):
        a = ax[i % 2, i // 2]
        m = m.copy(); m[depth[i] < 0] = np.nan                 # misses drawn white
        im = a.imshow(m.T, origin="lower", cmap="coolwarm", vmin=-4.5, vmax=4.5,
                      interpolation="nearest")
        a.set_title(nm); fig.colorbar(im, ax=a, shrink=.7)
    fig.suptitle(f"{p.stem}: hydrophobicity of the residue each ray hit. "
                 f"Red = greasy (+4.5), blue = water-loving (-4.5), white = miss")
    fig.tight_layout(); plt.show()
    return hyd, info


def run_all(time_limit=None):
    """Step 2: every chain, in chunks that match data/depth_maps_192 one for one. Resumable."""
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in SPLITS:
        files = sorted((GO_DIR / s).glob("*.pdb"))
        for c in range(0, len(files), PER_CHUNK):
            jobs.append((s, c // PER_CHUNK, files[c:c + PER_CHUNK]))
    todo = [j for j in jobs if not (CHUNKS / f"{j[0]}_{j[1]:04d}.csv").exists()]
    print(f"{sum(len(j[2]) for j in jobs):,} chains -> {len(jobs)} chunks, cube {N}^3 at {VOXEL} A, "
          f"processor only. Done already: {len(jobs) - len(todo)}, to do: {len(todo)}")

    for k, (s, c, files) in enumerate(todo):
        if time_limit and time.time() - t0 > time_limit:
            print("Time limit reached: re-run to continue."); break
        name = f"{s}_{c:04d}"
        ref, ref_rows = stored_depths(name)                    # the depths to check against
        ref_pos = {r["chain"]: r for r in ref_rows}
        maps, rows = [], []
        for p in files:
            chain = p.stem.rsplit("_", 1)[0]
            row = {"file": p.name, "chain": chain, "split": s, "chunk_file": name + ".npz"}
            try:
                hyd, depth, info = make_one(p)
                r0 = ref_pos.get(chain)
                if r0 is None or r0["status"] != "ok":
                    raise ValueError(f"not an ok chain in depth_maps_192 ({r0 and r0['status']})")
                if not (depth == ref[int(r0["position"])]).all():
                    raise ValueError("depths differ from data/depth_maps_192")
                if int(r0["position"]) != len(maps):
                    raise ValueError(f"position {len(maps)} here, {r0['position']} in depth_maps_192")
            except Exception as e:
                row["status"] = f"skipped: {e}"; rows.append(row); continue
            row.update(status="ok", position=len(maps), **info)
            maps.append(hyd); rows.append(row)
        arr = np.stack(maps) if maps else np.zeros((0, 6, N, N), np.float16)
        np.savez_compressed(CHUNKS / f"{name}.npz", hydro=arr)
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
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    hits = sum(int(x["hit_rays"]) for x in ok)
    nov = sum(int(x["no_value_rays"]) for x in ok)
    print(f"\nChunks done {len(done)}/{len(jobs)}. Chains with maps: {len(ok):,}. "
          f"Skipped: {len(allrows) - len(ok)}. Disk: {gb:.2f} GB.")
    print(f"Rays that hit the protein: {hits:,}; of those, {nov:,} "
          f"({100.0 * nov / max(hits, 1):.4f} %) stopped on something with no Kyte-Doolittle value "
          f"and store -1 like a miss.")
    for x in allrows:
        if x["status"] != "ok": print("  ", x["split"], x["file"], x["status"])


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--check" in args:
        check()
    elif "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1] if len(args) > i + 1 else "154L-A_1")
    elif "--all" in args:
        nums = [a for a in args if not a.startswith("-")]
        run_all(float(nums[0]) if nums else None)
    else:
        print(__doc__)
