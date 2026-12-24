# data/

Nothing here is tracked except this file. The folder marks the project root (see
`code/research_paths.py`) and receives:

| path | what | how it gets here |
|---|---|---|
| `raw/GeneOntology/` | the benchmark: 36,635 PDB chain files, annotations, split lists | download `GeneOntology.zip` from [doi:10.5281/zenodo.6622158](https://doi.org/10.5281/zenodo.6622158) (1.69 GB, CC BY 4.0) |
| `depth_maps_192/` | six-view depth maps, 0.37 GB | `code/build_depth_maps_192.py --all` |
| `voxels_192/` | 1 Å occupancy grids for the 3D control, 0.34 GB | `code/build_voxels_192.py --all` |
