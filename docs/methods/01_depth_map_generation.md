# Protocol: six-view depth-map generation

Code: `code/build_depth_maps_192.py`.
Output: `data/depth_maps_192/` (0.37 GB, not in the repository; the script rebuilds it).

## Steps, exactly as the code performs them

1. **Read atoms** (`box_size_check.read_atoms`). ATOM and HETATM records of the first model;
   water (HOH) and hydrogen/deuterium skipped. Files with a two-letter chain identifier shift
   every field one column right; the reader detects this on the first atom line and applies the
   shift to the whole file. 1,171 chains needed it.
2. **Radii.** C 1.70, N 1.55, O 1.52, S 1.80 A; 1.80 A for any other element.
3. **Centre and orient.** Subtract the atom centroid; eigen-decompose the coordinate covariance;
   order axes longest first; for the first two axes, flip the axis if the mean cube of the
   projected coordinates is negative (a fixed skew-sign rule); set the third axis to the cross
   product of the first two, so the frame is right-handed and the structure is never mirrored.
4. **Fit the box.** The box is 192 x 192 x 192 voxels of 1.0 A with a 2-voxel gap at each wall,
   so a chain up to 188 A fits. A longer chain is scaled down evenly in all three directions,
   atom radii included, until it fits; the factor is stored (1.0 otherwise). 117 of 36,635 chains
   were scaled; none were skipped.
5. **Centre in the box.** The middle of the chain's bounding box is put at the middle of the cube.
6. **Cast rays.** For each of the three axes and each pixel of the two faces perpendicular to it,
   the ray's value is the number of empty voxels before it enters any atom's sphere, or -1 for a
   miss. Implemented analytically: for each atom and each pixel within its radius, the
   entry and exit voxel along the ray axis are computed from the sphere equation, and the
   per-pixel minimum entry and maximum exit are kept.
7. **Store.** Six int16 maps a chain, order: x from minus, x from plus, y from minus, y from plus,
   z from minus, z from plus. Chunks of 100 chains as `savez_compressed`, with a per-chunk CSV
   written last so an interrupted chunk is simply redone, and a combined `index.csv`.

## Measured outcome

All 36,635 chains built, 0 skipped, 0.37 GB on disk, about 22 minutes, 10.1 KB a chain.
For a typical chain roughly 95% of map pixels are misses, because the median chain needs only
about 71 A of the 192 A box.

## Variants built but not used in the headline result

- `build_depth_maps_scaled.py`: per-protein ray spacing (longest side / 188 px, floor 0.25 A/px)
  so every protein fills its map, with the spacing fed to the network as an extra input. Built
  for all chains (1.82 GB). Gave no gain on molecular function (0.3180 against 0.3259).
- `build_depth_hydro_192.py`: a second set of six maps holding the Kyte-Doolittle hydrophobicity
  of the residue each ray stopped on, -1 for a miss. Built for all chains (223 MB). 4.12% of
  protein-hitting rays stop on a ligand, metal or UNK residue with no hydrophobicity value and
  also store -1. Verified by re-casting every ray and matching all 36,635 chains against the
  original maps pixel for pixel, which were left untouched.
