# Six-view depth maps of protein structure

Code and experimental records for the study **"To what extent does protein geometry alone encode
information relevant to biological function?"** (manuscript in preparation).

A protein chain is centred, rotated onto its principal axes and placed in a 192 Å cube. Rays are
cast inwards from each of the six faces, and every pixel records how far its ray travelled before
it met an atom. A chain becomes six 192 × 192 integer images, about 10 KB, which carry shape and
nothing else: no residue identities, no sequence, no evolutionary profile. Three ResNet-18
branches, one per pair of opposite views, predict the 320 Gene Ontology cellular-component terms.

The repository holds the code that produced every number in the paper, the per-epoch log of every
training run, the frozen split of the second experiment, the result tables and the figures. It
does not hold the benchmark data (download it, 1.69 GB) or the trained weights (686 MB, for the
data deposit).

## What was measured

Protein-centric Fmax, mean ± sample standard deviation over five seeds, each beside the frequency
baseline measured on the same chains with the same code. The two experiments are never combined,
and only headroom over each split's own baseline is comparable between them.

| | chains | Fmax | frequency baseline | headroom |
|---|---:|---|---:|---:|
| **Experiment 1**, the DeepFRI/GearNet split, validation | 1,298 | 0.3358 ± 0.0058 | 0.2495 | +0.086 |
| **Experiment 1**, test, scored once under a signed protocol | 3,415 | 0.2785 ± 0.0184 | 0.3177 | −0.039 |
| **Experiment 2**, grouped split, validation | 2,402 | 0.2799 ± 0.0046 | 0.2620 | +0.018 |
| **Experiment 2**, test, scored once | 2,386 | 0.2950 ± 0.0028 | 0.2686 | +0.026 |

Experiment 2 rebuilds the split so that no evaluation chain reaches 30% sequence identity to any
training chain, around 90% having no detectable alignment at all, with annotation density matched
across splits. Both experiments' validation sets turn out to be density-matched to their
training sets: Experiment 1 at 5.21 labels per labelled chain against 5.24, measured afterwards
rather than designed, and Experiment 2 at 6.59 against 6.62, by construction. Experiment 1's test
set is not, at 11.71. The principal methodological difference between those two rows is how the
split was built:
Experiment 2 controls sequence-family relatedness and matches annotation density, while other
characteristics of the two sets are neither controlled nor measured here. The margin over base
rates is about five times smaller on the grouped split, which is not attributed to grouping alone.
The runs fit the training data in both cases (training Fmax 0.49–0.67 in Experiment 2), so this
is failure to transfer rather than failure to learn.

Against a matched 3D ResNet-18 on 1 Å occupancy grids of the same chains, the depth maps trained
11.4× faster per epoch, in 4.7× less GPU memory, with 14.9× faster inference at batch 8 (one
laptop GPU, two implementations; `tables/table2_computational_cost.csv` carries the
qualifications). That voxel network stayed at base rates at 1,000 and 11,300 training chains
across four learning rates while the same code fitted 8 and 100 chains, which is reported as a
failure of this configuration and not of 3D convolutional networks.

Each five-seed mean is the mean of the per-seed values as they are reported, rounded to four
decimals, which is the convention `code/collect_seeds.py` has used throughout and the convention
the paper follows: Experiment 1's validation seeds 0.3291, 0.3443, 0.3334, 0.3337 and 0.3383
average 0.33576, which is 0.3358. Averaging the unrounded per-epoch logs instead gives 0.33574.
The reported values are the rounded-seed ones, here and in the paper.

`python code/check_records.py` recomputes every number above from the logs in `records/`. It needs
no GPU and no download.

## Layout

```
code/                   everything that builds, trains, checks, measures and draws
  build_depth_maps_192.py   the six-view depth maps
  build_voxels_192.py       the matched 1 Å occupancy grids
  mf_train_nov3d.py         the depth-map model: data, model, training, scoring, both splits
  train_voxel_3d.py         the 3D control; imports labels, Fmax and splits from the above
  norm_layers.py accum.py warmup.py stopping.py    shared by both models, so the comparison
                                                   is matched by construction
  preflight.py              the nine-stage pre-training validation protocol, stages 1-8
  overfit_2d_vs_3d.py       stage 6 on both models over the identical 100 chains
  final_test_evaluation.py  the single locked test evaluation of Experiment 1
  check_records.py          recompute the paper's numbers from records/
  figure_*.py figures_submission.py   every figure
experiment2_grouped_split/  the grouped split: builder, independent verifier, frozen manifest
records/                    per-epoch logs, settings and status of every run; the scored results
tables/                     the paper's tables 1-12
figures/                    the paper's figures, at 600 dpi
docs/                       methods protocols, data notes, and the protocols fixed in advance
REPRODUCE.md                the exact commands, in order
```

`experiment2_grouped_split/frozen/split_designG.csv` is checked by SHA-256 whenever
`--exp2` runs, so a run cannot quietly train on a different split from the approved one.

## Installation

Python 3.10 and TensorFlow 2.10, which is the last release with native Windows GPU support and
the version every result was produced with. A 16 GB GPU runs the depth-map model comfortably and
the 3D control at its limit.

```
conda env create -f environment.yml && conda activate protein-depth      # or
pip install -r requirements.txt
```

The analysis and figure scripts, and `check_records.py`, need only NumPy, pandas and matplotlib.

## Honest notes

- **No path is hard-coded in the code.** `code/research_paths.py` resolves the project root from
  `PROTEIN_RESEARCH_ROOT`, or by finding the `data/` folder the repository ships with, so a plain
  clone works unconfigured.
- `mf_train_nov3d.py` carries the whole depth-map pipeline, every variant behind a flag, and is
  named for the molecular-function task it was first written for. Cellular component is `--cc1`,
  and the grouped split is `--exp2`.
- TensorFlow determinism flags are not set, so a seed reproduces the configuration and the data
  order but not the last decimal.
- Runs made before 22 December 2026 were unseeded and cannot be reproduced exactly. They are in
  `records/` and in `tables/table4_all_training_runs.csv`, reported as single unseeded runs.
- The documents in `docs/records/` and the `settings.json` files in `records/` are verbatim
  historical records, kept as written on the day, including the absolute paths and working folder
  names of the original machine. Fifteen `settings.json` files therefore still name
  `F:\Protein Research`: that is what those runs were given, and it is left as recorded.

## Data and licence

The benchmark is third party: `GeneOntology.zip`, [doi:10.5281/zenodo.6622158](https://doi.org/10.5281/zenodo.6622158),
CC BY 4.0, packaged from the split and labels of DeepFRI (Gligorijević et al., *Nature
Communications* 12:3168, 2021) and distributed with GearNet (arXiv:2203.06125). Cite those rather
than this repository for the data.

**The code is released under the MIT Licence** ([`LICENSE`](LICENSE)); **the paper is CC BY 4.0**,
the licence PLOS ONE publishes under, and the figures and tables here are the paper's own, so they
go with the paper. The written documentation and the experimental records are CC BY 4.0 too, as
deposited on Zenodo. Files that list benchmark chain identifiers, term names or label counts are
derived from the benchmark above and keep its terms. [LICENSING.md](LICENSING.md) sets this out
material by material; authorship and citation are in [CITATION.cff](CITATION.cff).

A snapshot of this repository is archived on Zenodo:
[doi:10.5281/zenodo.25660503](https://doi.org/10.5281/zenodo.25660503), published 26 December
2026, CC BY 4.0 with the code under MIT. That record holds `Protein_2D-main.zip`, which is
commit `a3894ac` of this repository, together with the per-protein predictions of both held-out
evaluations. To cite every version at once, use the concept DOI
[doi:10.5281/zenodo.25660502](https://doi.org/10.5281/zenodo.25660502), which always resolves to
the latest. Later commits here are not in that record unless a new version is deposited.
