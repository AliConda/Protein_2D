# Protocol: protein preprocessing and orientation

## What is read

- Input: one PDB file per chain from the benchmark archive. No structure prediction, no
  re-refinement, no alignment; coordinates are used as distributed.
- Excluded: water, hydrogen and deuterium. Included: all other ATOM and HETATM heavy atoms,
  which means ligands, metals and modified residues are part of the shape.
- Only the first model of a multi-model file is used (reading stops at `ENDMDL`).
- Known reader fix: 1,171 benchmark files use a two-letter chain identifier, which shifts all
  columns after the chain field one place right. Without the fix these files fail to parse.
  See `01_depth_map_generation.md` step 1.

## Orientation, and its known weakness

Centring is on the plain atom centroid, every atom weighted equally. Orientation is the principal
axes of the atom coordinates, longest first, with the skew-sign rule and the right-handed third
axis described in step 3 of the depth-map protocol. There is no augmentation anywhere in this
project: flipping or rotating the maps would destroy the fixed orientation the representation
depends on, so augmentation was ruled out by decision rather than left untried.

**Limitation to state in the paper.** When two principal axes have nearly equal eigenvalues the
chosen frame is unstable: a small coordinate change can swap them and produce very different
maps. The eigenvalues of every chain are recorded in the index files
(`data/depth_maps_192/index.csv`, written by the builder), so the size of this population can be quantified, but
**this analysis has not been run.** It is an open limitation.

## Box fitting

Box 192 A; 99.35% of chains fit without scaling; the longest chain needs 773 A. 117 chains were
scaled down evenly rather than cropped, so no atom is ever discarded, and the scale factor is
stored per chain so the shrink is recoverable and auditable.
`code/box_size_check.py` measures the extent of every chain.
