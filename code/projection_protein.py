"""
projection_protein.py  -  "Projection protein data"

Turns one protein structure into three 2D projection matrices, XY, XZ and YZ.

THE REPRESENTATION
------------------
Every atom i has Cartesian coordinates (x_i, y_i, z_i). Each atom is written
into all three matrices:

    plane | pixel position (horizontal, vertical) | value stored at that pixel
    ------+---------------------------------------+--------------------------------------------
    XY    | (x, y)                                | z = signed perpendicular distance of the atom
          |                                       |     from the XY plane
    XZ    | (x, z)                                | y = signed perpendicular distance from the XZ plane
    YZ    | (y, z)                                | x = signed perpendicular distance from the YZ plane

Example: an atom at (3, 5, 8) gives XY pixel (3, 5) storing +8, XZ pixel (3, 8)
storing +5 and YZ pixel (5, 8) storing +3.

Why the stored value equals a coordinate: all three projection planes pass
through the origin (the XY plane is z = 0, the XZ plane is y = 0, the YZ plane
is x = 0), so an atom's signed perpendicular distance from a plane is exactly
its coordinate along the axis at right angles to that plane. The sign is kept:
+ means the atom is on the positive side of the plane, - on the negative side.

WHERE THE ORIGIN IS (centring)
------------------------------
The original file coordinates are kept unchanged. The projections are built
from CENTRED coordinates: centred = original - centre. So the origin, and with
it all three projection planes, sits at the protein's centre. How the centre is
computed is a setting (centre_method):
    "centroid" (default) - plain average of the selected atoms' coordinates,
                           every atom counted equally (no mass weighting)
    "bbox"               - middle of the bounding box: (min + max) / 2 on each axis
    "none"               - the file's own origin (0, 0, 0); no shift
    (a, b, c)            - any centre you give, in Å
No rotation is applied. The projection functions themselves never see the
centring choice: they take whatever coordinates they are given.

PIXELS
------
Pixels are square and the same size (pixel_size, in Å) in all three matrices.
For each axis, pixel index = floor((coordinate - min_coordinate) / pixel_size),
where min_coordinate is the smallest centred coordinate of the protein along
that axis. Continuous coordinates are never rounded anywhere else: the stored
values are the exact signed distances, kept in 64-bit floating point.

COLLISIONS
----------
When several atoms land on the same pixel ("a collision"), nothing is averaged,
overwritten or dropped. Each matrix is stored as a list of atoms per pixel:
every atom keeps its identity (index into the atom table) and its own signed
perpendicular distance.

No machine learning anywhere in this file.
"""
from pathlib import Path
import json
import math
import sys

import numpy as np
import pandas as pd

# The benchmark reader's column-shift fix (two-letter chain IDs push every column
# after the chain ID one place right) lives in box_size_check.py; reuse it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from box_size_check import _xyz  # noqa: E402

PLANES = {            # name: (horizontal axis, vertical axis, perpendicular axis); 0=x 1=y 2=z
    "XY": (0, 1, 2),
    "XZ": (0, 2, 1),
    "YZ": (1, 2, 0),
}
AXIS = "xyz"

# Modified amino acids that some files write as HETATM although they are part of
# the protein chain (e.g. MSE = selenomethionine). Kept by default.
MODIFIED_AA = {"MSE", "SEP", "TPO", "PTR", "CSO", "CSD", "CME", "OCS", "MLY", "M3L",
               "HYP", "KCX", "LLP", "PCA", "SEC", "PYL", "CAS", "CSX", "FME", "ALY"}
WATER = {"HOH", "WAT", "DOD"}

DEFAULT_PIXEL_SIZES = (2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01, 0.001)
EPS = 1e-9   # in pixel units: stops a coordinate that sits exactly on a pixel edge
             # being pushed into the pixel below by floating-point rounding


# ---------------------------------------------------------------------------
# 1. Reading the structure
# ---------------------------------------------------------------------------
def read_structure(path, exclude_h=False, hetero="modified", keep_altlocs=False):
    """Read atoms of the first model into a table, one row per atom.

    path          .pdb / .ent (own reader, with the two-letter-chain-ID fix) or
                  .cif / .mmcif (via Biopython).
    exclude_h     True drops hydrogen (and deuterium) atoms.
    hetero        which HETATM records to keep: "modified" (default, only modified
                  amino acids that belong to the chain, list MODIFIED_AA),
                  "all" (every non-water HETATM, e.g. ligands, metals), "none".
                  Water is never a protein atom and is always left out.
    keep_altlocs  Some crystal structures record one atom at two or more
                  "alternative locations" (the atom was seen in two places).
                  False (default) keeps the first location only, so each real
                  atom appears once; True keeps every location as its own row.

    Columns: record, serial, atom_name, altloc, res_name, chain, res_num, icode,
             element, x, y, z  (x, y, z = original file coordinates, Å).
    """
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".cif", ".mmcif"):
        df = _read_mmcif(path)
    else:
        df = _read_pdb(path)
    if len(df) == 0:
        raise ValueError(f"no atoms read from {path}")

    keep = ~df.res_name.isin(WATER)
    het = df.record == "HETATM"
    if hetero == "none":
        keep &= ~het
    elif hetero == "modified":
        keep &= ~het | df.res_name.isin(MODIFIED_AA)
    elif hetero != "all":
        raise ValueError("hetero must be 'modified', 'all' or 'none'")
    if exclude_h:
        keep &= ~df.element.isin(["H", "D"])
    df = df[keep]
    if not keep_altlocs:
        key = ["chain", "res_num", "icode", "res_name", "atom_name"]
        df = df[~df.duplicated(subset=key, keep="first")]
    return df.reset_index(drop=True)


def _read_pdb(path):
    rows = []
    s = None   # column shift: 0 standard, 1 for two-letter chain IDs (see box_size_check.py)
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if s is None:
                try:
                    _xyz(line, 0)
                    s = 0
                except ValueError:
                    _xyz(line, 1)
                    s = 1
            name = line[12:16].strip()
            el = line[76 + s:78 + s].strip().upper() if len(line) > 76 + s else ""
            if not el:
                el = name[:1].upper()
            x, y, z = _xyz(line, s)
            rows.append(dict(record=line[0:6].strip(), serial=int(line[6:11]),
                             atom_name=name, altloc=line[16].strip(),
                             res_name=line[17:20].strip(), chain=line[21:22 + s].strip(),
                             res_num=int(line[22 + s:26 + s]), icode=line[26 + s].strip(),
                             element=el, x=x, y=y, z=z))
    return pd.DataFrame(rows)


def _read_mmcif(path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict   # pip install biopython
    d = MMCIF2Dict(str(path))

    def col(key, default=""):
        v = d.get("_atom_site." + key)
        if v is None:
            return None
        return ["" if t in ("?", ".") else t for t in v]

    n = len(d["_atom_site.Cartn_x"])
    model = col("pdbx_PDB_model_num") or ["1"] * n
    first = model[0]
    get = lambda k, alt=None: col(k) or (col(alt) if alt else None) or [""] * n
    df = pd.DataFrame(dict(
        record=get("group_PDB"), serial=[int(v) for v in get("id")],
        atom_name=get("auth_atom_id", "label_atom_id"), altloc=get("label_alt_id"),
        res_name=get("auth_comp_id", "label_comp_id"), chain=get("auth_asym_id", "label_asym_id"),
        res_num=[int(v) if v else 0 for v in get("auth_seq_id", "label_seq_id")],
        icode=get("pdbx_PDB_ins_code"), element=[e.upper() for e in get("type_symbol")],
        x=[float(v) for v in d["_atom_site.Cartn_x"]],
        y=[float(v) for v in d["_atom_site.Cartn_y"]],
        z=[float(v) for v in d["_atom_site.Cartn_z"]]))
    return df[np.asarray(model) == first].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Centring (kept separate from the projection on purpose)
# ---------------------------------------------------------------------------
def protein_centre(xyz, method="centroid"):
    """Return the centre (3 numbers, Å). See the module notes for the methods."""
    if isinstance(method, str):
        if method == "centroid":
            return xyz.mean(axis=0)
        if method == "bbox":
            return (xyz.min(axis=0) + xyz.max(axis=0)) / 2
        if method == "none":
            return np.zeros(3)
        raise ValueError("centre_method must be 'centroid', 'bbox', 'none' or 3 numbers")
    c = np.asarray(method, dtype=float)
    assert c.shape == (3,)
    return c


# ---------------------------------------------------------------------------
# 3. Grid and projection
# ---------------------------------------------------------------------------
def make_grid(coords, pixel_size):
    """Pixel grid covering the coordinates: per-axis minimum (Å) and pixel count."""
    lo = coords.min(axis=0)
    n = np.floor((coords.max(axis=0) - lo) / pixel_size + EPS).astype(np.int64) + 1
    return lo, n


def pixel_index(coords, lo, pixel_size):
    """Continuous coordinates (N x 3, Å) -> integer pixel index along each axis."""
    return np.floor((coords - lo) / pixel_size + EPS).astype(np.int64)


def project(coords, pixel_size):
    """Make the three projection matrices from coordinates (N x 3, Å).

    The coordinates are used as given: centre them before calling if you want
    the planes through the protein centre. Returns a dict with grid info and,
    for each plane, a lossless matrix in "list of atoms per pixel" form:

      atom_h, atom_v   pixel position of every atom (horizontal, vertical index)
      atom_value       signed perpendicular distance of every atom from the plane
      pix_h, pix_v     the occupied pixels, sorted
      pix_count        number of atoms in each occupied pixel
      pix_start        atoms of occupied pixel k are pix_atoms[pix_start[k]:pix_start[k]+pix_count[k]]
      pix_atoms        atom indices (rows of the atom table), grouped by pixel
      shape            matrix size (horizontal pixels, vertical pixels)
    """
    lo, n = make_grid(coords, pixel_size)
    idx = pixel_index(coords, lo, pixel_size)
    out = dict(pixel_size=float(pixel_size), grid_min=lo, grid_n=n, planes={})
    for name, (h, v, p) in PLANES.items():
        ih, iv = idx[:, h], idx[:, v]
        flat = ih * n[v] + iv                          # one number per pixel
        order = np.argsort(flat, kind="stable")        # group atoms by pixel
        uflat, start, count = np.unique(flat[order], return_index=True, return_counts=True)
        out["planes"][name] = dict(
            axes=(AXIS[h], AXIS[v], AXIS[p]), shape=(int(n[h]), int(n[v])),
            atom_h=ih, atom_v=iv, atom_value=coords[:, p].copy(),
            pix_h=uflat // n[v], pix_v=uflat % n[v], pix_count=count,
            pix_start=start, pix_atoms=order)
    return out


def dense_matrices(plane, max_cells=20_000_000):
    """Full-size matrices for one plane, or None if the grid is too big.

    count[h, v]  number of atoms at the pixel (0 = empty)
    value[h, v]  the signed perpendicular distance where exactly ONE atom sits;
                 NaN where the pixel is empty OR holds several atoms. Collided
                 pixels are not given a single number, because that would mean
                 overwriting or averaging; their atoms are in the per-pixel lists.
    Index order: first index horizontal, second vertical.
    """
    nh, nv = plane["shape"]
    if nh * nv > max_cells:
        return None
    count = np.zeros((nh, nv), dtype=np.int32)
    count[plane["pix_h"], plane["pix_v"]] = plane["pix_count"]
    value = np.full((nh, nv), np.nan)
    one = plane["pix_count"] == 1
    atoms = plane["pix_atoms"][plane["pix_start"][one]]
    value[plane["pix_h"][one], plane["pix_v"][one]] = plane["atom_value"][atoms]
    return count, value


# ---------------------------------------------------------------------------
# 4. Collision statistics
# ---------------------------------------------------------------------------
def collision_stats(proj):
    """One row per plane with the collision counts."""
    rows = []
    for name, pl in proj["planes"].items():
        c = pl["pix_count"]
        n_atoms = int(c.sum())
        in_coll = int(c[c > 1].sum())
        rows.append(dict(
            pixel_size_A=proj["pixel_size"], plane=name,
            matrix_size=f"{pl['shape'][0]} x {pl['shape'][1]}",
            atoms=n_atoms, occupied_pixels=len(c), collided_pixels=int((c > 1).sum()),
            atoms_in_collisions=in_coll,
            pct_atoms_in_collisions=100.0 * in_coll / n_atoms,
            max_atoms_per_pixel=int(c.max())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Reconstruction check
# ---------------------------------------------------------------------------
def reconstruct(proj, centre, original):
    """Recover 3D coordinates from the matrices and compare with the originals.

    Reads only the per-pixel lists (pixel position, atom identity, stored value).

    Test A (all three matrices, atoms matched by identity):
        x from the YZ value, y from the XZ value, z from the XY value, then the
        centre added back. Expected error 0, apart from floating-point rounding.
    Test B (one matrix alone):
        the two in-plane coordinates are known only as the pixel's centre, the
        third is the stored value. Expected error at most half a pixel per
        in-plane axis, i.e. at most pixel_size * sqrt(2) / 2 in 3D.
    """
    N = len(original)
    p, lo = proj["pixel_size"], proj["grid_min"]
    rec_a = np.full((N, 3), np.nan)
    rows = []
    for name, pl in proj["planes"].items():
        h, v, perp = PLANES[name]
        # walk the per-pixel lists, so this really tests the stored matrix
        atom = pl["pix_atoms"]
        pix_of_atom = np.repeat(np.arange(len(pl["pix_count"])), pl["pix_count"])
        val = pl["atom_value"][atom]
        rec_a[atom, perp] = val
        rec_b = np.empty((N, 3))
        rec_b[atom, h] = lo[h] + (pl["pix_h"][pix_of_atom] + 0.5) * p
        rec_b[atom, v] = lo[v] + (pl["pix_v"][pix_of_atom] + 0.5) * p
        rec_b[atom, perp] = val
        err = np.linalg.norm(rec_b + centre - original, axis=1)
        rows.append(dict(pixel_size_A=p, test=f"B: {name} matrix alone",
                         mean_error_A=err.mean(), max_error_A=err.max(),
                         bound_A=p * math.sqrt(2) / 2))
    err = np.linalg.norm(rec_a + centre - original, axis=1)
    rows.insert(0, dict(pixel_size_A=p, test="A: three matrices, atoms matched by identity",
                        mean_error_A=err.mean(), max_error_A=err.max(), bound_A=0.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Pictures
# ---------------------------------------------------------------------------
EMPTY_RGB = (1.0, 1.0, 1.0)            # white
COLLISION_RGB = (0.098, 0.098, 0.098)  # near black
DIVERGING = ["#1757ac", "#b8b8b8", "#b3261e"]   # blue (-) / grey (0) / red (+)


def _plane_image(pl, lo, p, vmax):
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list("signed", DIVERGING)
    norm = mcolors.Normalize(-vmax, vmax)
    nh, nv = pl["shape"]
    img = np.ones((nv, nh, 3)) * EMPTY_RGB            # rows = vertical, for imshow
    one = pl["pix_count"] == 1
    atoms = pl["pix_atoms"][pl["pix_start"][one]]
    img[pl["pix_v"][one], pl["pix_h"][one]] = cmap(norm(pl["atom_value"][atoms]))[:, :3]
    many = ~one
    img[pl["pix_v"][many], pl["pix_h"][many]] = COLLISION_RGB
    h, v, _ = PLANES_BY_AXES[pl["axes"]]
    extent = (lo[h], lo[h] + nh * p, lo[v], lo[v] + nv * p)
    return img, extent, cmap, norm


PLANES_BY_AXES = {(AXIS[h], AXIS[v], AXIS[q]): (h, v, q) for h, v, q in PLANES.values()}


def plot_projections(proj, out_png=None, title="", max_cells=20_000_000):
    """Three matrices side by side, each with its colour bar. Returns the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    p, lo = proj["pixel_size"], proj["grid_min"]
    vmax = max(np.abs(pl["atom_value"]).max() for pl in proj["planes"].values())
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), constrained_layout=True)
    for ax, (name, pl) in zip(axes, proj["planes"].items()):
        if pl["shape"][0] * pl["shape"][1] > max_cells:
            ax.text(0.5, 0.5, "matrix too large to draw", ha="center", transform=ax.transAxes)
            continue
        img, extent, cmap, norm = _plane_image(pl, lo, p, vmax)
        ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
        h, v, perp = pl["axes"]
        ax.set_xlabel(f"{h} (Å, centred)")
        ax.set_ylabel(f"{v} (Å, centred)")
        ax.set_title(f"{name} matrix (pixel value = {perp})")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, shrink=0.8, label=f"{perp}: signed perpendicular distance (Å)")
        for s in ax.spines.values():
            s.set_color("#999999")
    fig.legend(handles=[Patch(facecolor=EMPTY_RGB, edgecolor="#999999", label="empty pixel"),
                        Patch(facecolor=COLLISION_RGB, label="2 or more atoms (collision)")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{title}   pixel size {p:g} Å")
    if out_png:
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    return fig


def plot_single(proj, plane, out_png=None, title=""):
    """One matrix on its own, larger."""
    import matplotlib.pyplot as plt
    p, lo = proj["pixel_size"], proj["grid_min"]
    pl = proj["planes"][plane]
    vmax = np.abs(pl["atom_value"]).max()
    img, extent, cmap, norm = _plane_image(pl, lo, p, vmax)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    h, v, perp = pl["axes"]
    ax.set_xlabel(f"{h} (Å, centred)")
    ax.set_ylabel(f"{v} (Å, centred)")
    ax.set_title(f"{title}  {plane} matrix, pixel {p:g} Å  (white = empty, black = collision)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 label=f"{perp}: signed perpendicular distance from the {plane} plane (Å)")
    if out_png:
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    return fig


def plot_collision_curve(stats, out_png=None, title=""):
    """Percentage of atoms in collisions against pixel size, one line per plane."""
    import matplotlib.pyplot as plt
    colours = {"XY": "#257de0", "XZ": "#f47230", "YZ": "#00b894"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    for name, g in stats.groupby("plane"):
        g = g.sort_values("pixel_size_A")
        ax.plot(g.pixel_size_A, g.pct_atoms_in_collisions, color=colours[name], lw=2,
                marker="o", ms=8, label=name)
    ax.set_xscale("log")
    ticks = sorted(stats.pixel_size_A.unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.invert_xaxis()                       # finer pixels to the right
    ax.set_xlabel("pixel size (Å, log scale; finer to the right)")
    ax.set_ylabel("atoms in collisions (%)")
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, title="matrix")
    ax.set_title(title)
    if out_png:
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 7. One protein, everything saved
# ---------------------------------------------------------------------------
def _tag(p):
    return f"pixel_{p:g}A"


def save_projection(proj, path, max_cells=20_000_000):
    """Save one resolution: lossless per-pixel lists for each plane, plus the
    full count / single-value matrices when they are not too big."""
    arrays = dict(pixel_size=proj["pixel_size"], grid_min=proj["grid_min"], grid_n=proj["grid_n"])
    for name, pl in proj["planes"].items():
        for k in ("atom_h", "atom_v", "atom_value", "pix_h", "pix_v", "pix_count",
                  "pix_start", "pix_atoms"):
            arrays[f"{name}_{k}"] = pl[k]
        arrays[f"{name}_shape"] = np.array(pl["shape"])
        dense = dense_matrices(pl, max_cells)
        if dense is not None:
            arrays[f"{name}_count"], arrays[f"{name}_value"] = dense
    np.savez_compressed(path, **arrays)


def run_protein(path, out_root, pixel_sizes=DEFAULT_PIXEL_SIZES, centre_method="centroid",
                exclude_h=False, hetero="modified", keep_altlocs=False,
                figure_pixel_sizes=(1.0, 0.25), max_cells=20_000_000, show=False):
    """Full experiment on one structure file. Returns (atoms, stats, recon)."""
    import matplotlib
    import matplotlib.pyplot as plt
    if not show:
        matplotlib.use("Agg", force=True)
    path = Path(path)
    out = Path(out_root) / path.stem
    for sub in ("projections", "atom_pixel_map", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    atoms = read_structure(path, exclude_h=exclude_h, hetero=hetero, keep_altlocs=keep_altlocs)
    original = atoms[["x", "y", "z"]].to_numpy(float)
    centre = protein_centre(original, centre_method)
    centred = original - centre
    atoms[["xc", "yc", "zc"]] = centred
    atoms.index.name = "atom"
    atoms.to_csv(out / "atoms.csv")
    np.savez(out / "atoms.npz", original=original, centred=centred, centre=centre)

    stats, recon = [], []
    for p in pixel_sizes:
        proj = project(centred, p)
        save_projection(proj, out / "projections" / f"{_tag(p)}.npz", max_cells)
        amap = pd.DataFrame(index=atoms.index)
        for name, pl in proj["planes"].items():
            amap[f"{name}_h"], amap[f"{name}_v"] = pl["atom_h"], pl["atom_v"]
            amap[f"{name}_value"] = pl["atom_value"]
            cnt = np.repeat(pl["pix_count"], pl["pix_count"])
            atoms_at = np.empty(len(atoms), dtype=np.int64)
            atoms_at[pl["pix_atoms"]] = cnt
            amap[f"{name}_atoms_in_pixel"] = atoms_at
        amap.to_csv(out / "atom_pixel_map" / f"{_tag(p)}.csv")
        stats.append(collision_stats(proj))
        recon.append(reconstruct(proj, centre, original))
        if p in figure_pixel_sizes:
            f = plot_projections(proj, out / "figures" / f"three_matrices_{_tag(p)}.png",
                                 title=path.stem, max_cells=max_cells)
            if not show:
                plt.close(f)
            for name in PLANES:
                f = plot_single(proj, name, out / "figures" / f"{name}_{_tag(p)}.png", path.stem)
                plt.close(f)
    stats = pd.concat(stats, ignore_index=True)
    recon = pd.concat(recon, ignore_index=True)
    stats.to_csv(out / "collision_stats.csv", index=False)
    recon.to_csv(out / "reconstruction.csv", index=False)
    f = plot_collision_curve(stats, out / "figures" / "collisions_vs_pixel_size.png", path.stem)
    if not show:
        plt.close(f)

    info = dict(input=str(path), n_atoms=len(atoms), centre_method=str(centre_method),
                centre_A=centre.tolist(), exclude_h=exclude_h, hetero=hetero,
                keep_altlocs=keep_altlocs, pixel_sizes_A=list(pixel_sizes),
                max_dense_cells=max_cells,
                note="value stored at each pixel = signed perpendicular distance of the atom "
                     "from the projection plane; planes pass through the chosen centre")
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    return atoms, stats, recon


# ---------------------------------------------------------------------------
# Many proteins: collision table only (nothing heavy is saved per protein)
# ---------------------------------------------------------------------------
def collision_table_many(paths, pixel_sizes=DEFAULT_PIXEL_SIZES, centre_method="centroid",
                         exclude_h=False, hetero="modified", keep_altlocs=False):
    """Collision statistics for many structures. One row per protein x pixel size x plane."""
    rows = []
    for path in paths:
        try:
            atoms = read_structure(path, exclude_h, hetero, keep_altlocs)
            xyz = atoms[["x", "y", "z"]].to_numpy(float)
            c = xyz - protein_centre(xyz, centre_method)
            for p in pixel_sizes:
                s = collision_stats(project(c, p))
                s.insert(0, "protein", Path(path).stem)
                rows.append(s)
        except Exception as e:  # keep going, but record the failure
            rows.append(pd.DataFrame([dict(protein=Path(path).stem, error=str(e))]))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="3D protein -> XY, XZ, YZ projection matrices")
    ap.add_argument("structure", help=".pdb or .cif file")
    ap.add_argument("--out", default="results/projection")
    ap.add_argument("--pixel-sizes", type=float, nargs="+", default=list(DEFAULT_PIXEL_SIZES))
    ap.add_argument("--centre", default="centroid", help="centroid | bbox | none")
    ap.add_argument("--exclude-h", action="store_true")
    ap.add_argument("--hetero", default="modified", choices=["modified", "all", "none"])
    ap.add_argument("--keep-altlocs", action="store_true")
    a = ap.parse_args()
    _, st, rc = run_protein(a.structure, a.out, a.pixel_sizes, a.centre, a.exclude_h,
                            a.hetero, a.keep_altlocs)
    pd.set_option("display.width", 200)
    print(st.to_string(index=False))
    print(rc.to_string(index=False))
