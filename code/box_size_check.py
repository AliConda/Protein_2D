"""
box_size_check.py  -  Nov3D project
Step: choose the map box size for the GO benchmark proteins.

What it does (read-only, changes no data files):
  1. reads every PDB chain file of the GeneOntology benchmark,
  2. keeps heavy atoms (no hydrogens, no water) with their real radius,
  3. centres the chain and turns it with PCA (longest direction = x),
  4. measures the chain's length along x, y, z (atom balls included),
     and the cube size needed to hold it when it sits in the box centre.

The sign rules (skew) only flip axes, so they do not change these lengths.
"""
from pathlib import Path
import numpy as np

RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
DEFAULT_RADIUS = 1.80  # rare other elements (Se, metals ...): use the largest


def _xyz(line, s):
    """Coordinates read from the fixed PDB columns, shifted right by s."""
    return float(line[30 + s:38 + s]), float(line[38 + s:46 + s]), float(line[46 + s:54 + s])


def read_atoms(pdb_path):
    """Return (coords N x 3, radii N) for heavy atoms of the first model.

    Some benchmark files have a two-letter chain ID (e.g. 6GAW-BU), which pushes
    every field after the chain ID one column to the right (81-char lines).
    The shift is found on the first atom line: if the standard columns do not
    read as numbers, the columns shifted by one are used for the whole file.
    """
    coords, radii = [], []
    s = None  # column shift for this file: 0 (standard) or 1 (two-letter chain ID)
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                if s is None:
                    try:
                        _xyz(line, 0)
                        s = 0
                    except ValueError:
                        _xyz(line, 1)  # raises if the line is broken another way
                        s = 1
                if line[17:20] == "HOH":
                    continue
                el = line[76 + s:78 + s].strip().upper()
                if not el:  # element column missing: take it from the atom name
                    el = line[12:16].strip()[:1].upper()
                if el in ("H", "D"):
                    continue
                coords.append(_xyz(line, s))
                radii.append(RADII.get(el, DEFAULT_RADIUS))
            elif line.startswith("ENDMDL"):
                break
    return np.asarray(coords, dtype=float), np.asarray(radii, dtype=float)


def pca_extents(coords, radii):
    """Centre + PCA turn, then lengths along x, y, z and the cube size needed."""
    c = coords - coords.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(c.T))
    vecs = vecs[:, ::-1]                      # longest direction first
    p = c @ vecs
    lo = (p - radii[:, None]).min(axis=0)
    hi = (p + radii[:, None]).max(axis=0)
    lengths = hi - lo                         # Å along x, y, z
    box_needed = 2 * np.maximum(np.abs(lo), np.abs(hi)).max()  # centred cube side, Å
    return lengths, box_needed


def measure_all(go_dir, out_csv=None):
    """Measure every .pdb under go_dir. Returns a pandas table (one row per chain)."""
    import pandas as pd
    from tqdm.auto import tqdm

    files = sorted(Path(go_dir).rglob("*.pdb"))
    rows = []
    for p in tqdm(files, desc="chains"):
        row = dict(chain=p.stem, split=p.parent.name, n_atoms=0,
                   len_x=np.nan, len_y=np.nan, len_z=np.nan, box_needed=np.nan, error="")
        try:
            xyz, r = read_atoms(p)
            if len(xyz) < 3:
                raise ValueError("fewer than 3 atoms")
            L, box = pca_extents(xyz, r)
            row.update(n_atoms=len(xyz), len_x=L[0], len_y=L[1], len_z=L[2], box_needed=box)
        except Exception as e:
            row["error"] = str(e)
        rows.append(row)
    df = pd.DataFrame(rows)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def summary(df, sizes=(96, 128, 160, 192, 256, 513)):
    """Print the spread of sizes, and what each box size would cost."""
    ok = df[df.error == ""]
    print(f"Chains measured: {len(ok)}   failed: {len(df) - len(ok)}")
    print("\nPercentiles (Å):")
    print(ok[["len_x", "len_y", "len_z", "box_needed"]]
          .quantile([0.50, 0.90, 0.95, 0.99, 0.999, 1.0]).round(1).to_string())
    print("\nBox side | chains that fit | storage for all chains (6 maps, float16)")
    for s in sizes:
        fit = (ok.box_needed <= s).mean() * 100
        gb = len(ok) * 6 * s * s * 2 / 1e9
        print(f"{s:7d}  | {fit:6.2f} %         | {gb:7.1f} GB")
