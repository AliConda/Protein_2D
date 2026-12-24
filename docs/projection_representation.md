# The projection representation (comparison, not the main method)

Code: `code/projection_protein.py` (needs `code/box_size_check.py` next to it, for the PDB column fix).

## What it makes
For one protein, three 2D matrices XY, XZ and YZ. Each atom is put at the pixel given by its two
in-plane coordinates, and the pixel stores the atom's **signed perpendicular distance from that
projection plane** (+ on one side, − on the other). Because all three planes pass through the
origin, those distances equal the atom's z (XY), y (XZ) and x (YZ) coordinates.

The origin is the protein's centre (setting `centre_method`): `"centroid"` = plain average of the
selected atoms' coordinates, every atom weighted equally (default); `"bbox"` = middle of the
bounding box, (min+max)/2 per axis; `"none"` = the file's own origin; or three numbers of your own.
Original coordinates are kept unchanged next to the centred ones. The projection functions take
any coordinates, so the centring choice can be changed without touching them.

Pixels: square, the same size in all three matrices. Pixel index along an axis =
floor((coordinate − smallest coordinate on that axis) / pixel size).

Collisions (several atoms in one pixel) are never averaged, overwritten or dropped: each matrix is
stored as a list of atoms per pixel, each with its atom number and its own signed distance.

## Default settings (change in the call)
| setting | default | meaning |
|---|---|---|
| pixel_sizes | 2, 1, 0.5, 0.25, 0.1, 0.05, 0.01, 0.001 Å | grid resolutions tested |
| centre_method | "centroid" | where the three planes cross |
| exclude_h | False | True leaves out hydrogen atoms |
| hetero | "modified" | non-standard records kept: "modified" = only modified amino acids such as MSE; "all" = also ligands, metals; "none". Water is always left out. |
| keep_altlocs | False | atoms recorded at two "alternative locations" in a crystal: keep only the first (False) or every one (True) |
| figure_pixel_sizes | 1, 0.25 Å | resolutions drawn as pictures |
| max_cells | 20 million | full-size matrices are saved only below this size; the per-pixel lists are always saved |

## Output folder `results/projection/<protein>\`
| file | content |
|---|---|
| atoms.csv / atoms.npz | one row per atom: identity (record, atom name, element, residue name and number, chain, ...), original x y z, centred xc yc zc, and the centre |
| projections\pixel_<size>A.npz | for XY, XZ, YZ: per-atom pixel and value (`XY_atom_h`, `XY_atom_v`, `XY_atom_value`), the lossless per-pixel lists (`XY_pix_h`, `XY_pix_v`, `XY_pix_count`, `XY_pix_start`, `XY_pix_atoms`), and when small enough the full matrices `XY_count` (atoms per pixel) and `XY_value` (signed distance where exactly one atom; NaN where empty or collided) |
| atom_pixel_map\pixel_<size>A.csv | for every atom: its pixel and value in each matrix and how many atoms share that pixel |
| collision_stats.csv | the resolution table (see below) |
| reconstruction.csv | the recovery check |
| figures\ | three matrices side by side, each matrix alone, collisions against pixel size |
| run_info.json | the settings used |

Collision table columns: atoms projected, occupied pixels, pixels with more than one atom, atoms in
those pixels, % of atoms in collisions, most atoms in one pixel.

Reconstruction check: **A** = x from YZ, y from XZ, z from XY, atoms matched by their stored atom
number (should be exact); **B** = one matrix alone, in-plane position known only as the pixel centre
(error at most half a pixel per in-plane axis, i.e. pixel size × 0.707 in 3D).

## Run

The packages in the main `requirements.txt` are enough; add `biopython` for `.cif` files.

```
python code/projection_protein.py data/raw/GeneOntology/test/11AS-A_0.pdb --out results/projection
```
