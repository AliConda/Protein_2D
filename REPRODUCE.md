# Reproducing the results

Times were measured on one NVIDIA GeForce RTX 4090 Laptop GPU (16,376 MiB) with TensorFlow 2.10
on Windows. Every command below was used to produce a result in the paper.

## 0. Without a GPU or a download

```
python code/check_records.py              # the paper's numbers, recomputed from records/
python code/figures_submission.py         # the seeds-and-cost figure, the 3D control, the
                                          # occupancy grid and the five unsubmitted supporting
                                          # figures, all from the recorded logs
python code/figure_categories.py          # the per-location figure
python code/figure_test_result.py         # the held-out result and its baseline
python code/figure_experiment2.py         # what survives when relatedness is removed
```

These read `records/` and write to `figures/`. Add `--results` to the first two to draw your own
runs from `results/` instead of the recorded ones. The file names the scripts write are the
working names, which differ from the paper's numbering for two figures; `figures/README.md` gives
the mapping and `code/prepare_submission_figures.py` applies it.

## 1. Paths

Nothing to edit. `code/research_paths.py` resolves the root from `PROTEIN_RESEARCH_ROOT`, else the
first folder at or above the code containing `data/` — which is the clone itself. To keep the data
elsewhere:

```
export PROTEIN_RESEARCH_ROOT=/scratch/protein     # Linux, macOS
set PROTEIN_RESEARCH_ROOT=D:\protein              # Windows
```

## 2. The data

Download `GeneOntology.zip` (1.69 GB, md5 `376be1f088cd1fe720e1eaafb701b5cb`) from
<https://doi.org/10.5281/zenodo.6622158> and unpack it into `data/raw/GeneOntology/`. It holds a `GeneOntology/` folder with the annotation
file, the sequences, the split lists, and `train.zip`, `valid.zip` and `test.zip`; unpack those
three in place as well, so that `data/raw/GeneOntology/` ends up with `train/`, `valid/`, `test/`,
`nrPDB-GO_annot.tsv`, `nrPDB-GO_sequences.fasta`, `nrPDB-GO_test.csv` and the three `.txt` lists.

## 3. Build the inputs

```
python code/build_depth_maps_192.py --one 154L-A_1   # one chain, with a picture
python code/build_depth_maps_192.py --all            # 36,635 chains, ~22 min, 0.37 GB
python code/build_voxels_192.py --all --workers 10   # the 3D control, ~6 min, 0.34 GB
python code/build_voxels_192.py --verify             # grids agree with the maps, ray by ray
```

## 4. The pre-training validation protocol — before any long run

Stages 1–8: input sanity, forward pass, loss, gradient flow, weight update, overfit 100 chains,
prediction diversity, short validation run. Exit code 0 means every stage attempted passed;
reports land in `results/preflight_*.csv`. The stages are repeated after any change to
normalisation, precision, learning rate, optimiser, architecture, input or loss.

```
python code/preflight.py --model 2d --cc1 --norm group --amp --micro 8 --lr 1e-4 \
       --n 100 --updates 600 --stages 1,2,3,4,5,6,7,8
python code/preflight.py --model 3d --cc1 --norm group --amp --lr 5e-4 --warmup 350
python code/overfit_2d_vs_3d.py --cc1 --n 100 --updates 600 --norm group --amp --lr 1e-4
```

`--slice random` draws stage 8's sample at random instead of taking the first chains
alphabetically; the recorded reports used the default, `head`.

## 5. Experiment 1 — the benchmark split, five seeds (~1.4 h a seed)

```
python code/mf_train_nov3d.py --cc1 --train --norm group --amp --micro 8 --lr 1e-4 --seed 1
...                                                                               --seed 5
python code/collect_seeds.py        # -> results/five_seeds_cc.csv, mean and sd
```

Each seed writes `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed<N>/`; the configuration is
in the folder name, so no run overwrites another.

Per-location analysis, from the five checkpoints:

```
python code/cc_category_analysis.py --dry     # labels and metrics only, no GPU
python code/cc_category_analysis.py
```

## 6. Experiment 1 — the single test evaluation

The test set is scored once. The script verifies the five checkpoint hashes first, refuses to
start without recorded approval, and refuses to write over an existing result.

```
python code/final_test_evaluation.py --dry-validation          # rehearsal on validation
python code/final_test_evaluation.py --approved "<name>, <date>"
```

The rehearsal must print 0.3291, 0.3443, 0.3332, 0.3336, 0.3383. The protocol it follows is
`docs/records/experiment1_test_protocol.md`.

## 7. Experiment 2 — the grouped, sequence-independent split

The split is frozen in `experiment2_grouped_split/frozen/` and need not be rebuilt. To rebuild it,
from the benchmark files, with [MMseqs2](https://github.com/soedinglab/MMseqs2) (15-6f452):

```
python experiment2_grouped_split/make_labelled_fasta.py \
       --fasta data/raw/GeneOntology/nrPDB-GO_sequences.fasta \
       --annot data/raw/GeneOntology/nrPDB-GO_annot.tsv \
       --index data/depth_maps_192/index.csv --out labelled.fasta
sh experiment2_grouped_split/frozen/make_similarity_graph.sh     # -> all.m8
python experiment2_grouped_split/frozen/build_split_designG.py \
       --annot data/raw/GeneOntology/nrPDB-GO_annot.tsv \
       --index data/depth_maps_192/index.csv --m8 all.m8 --out split_designG.csv
python experiment2_grouped_split/frozen/verify_split.py \
       --manifest split_designG.csv --annot data/raw/GeneOntology/nrPDB-GO_annot.tsv \
       --index data/depth_maps_192/index.csv --m8 all.m8
```

The builder uses no random number generator and reproduces the frozen manifest byte for byte
(SHA-256 `4324605744ecf435ef8e9684ffb88cba69148363db7ca55eb336bdf76b0506f6`). `verify_split.py`
does not import the builder: it re-derives the families, the identity checks, the prevalences and
the baselines from the primary files, and runs 11 checks.

Then the preflight on the new training set, the five seeds, and the single test pass:

```
python code/preflight.py --model 2d --exp2 --norm group --amp --micro 8 --lr 1e-4 \
       --stages 1,2,3,4,5,6,7,8
python code/mf_train_nov3d.py --exp2 --train --norm group --amp --micro 8 --lr 1e-4 --seed 1
...                                                                                --seed 5
python code/mf_train_nov3d.py --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 1 \
       --test --final-test
```

Without `--final-test` the code refuses to read that test set. The rules fixed before these runs
are `docs/records/experiment2_protocol.md`.

## 8. The 3D control (22.6 minutes an epoch)

```
python code/train_voxel_3d.py --cc1 --train --norm group --amp --lr 5e-4 --warmup 350 \
       --max-epochs 10 --seed 1
python code/train_voxel_3d.py --cc1 --train --norm group --amp --lr 5e-4 --warmup 350 \
       --max-epochs 100 --train-n 1000 --seed 1      # the 1,000-chain scaling probe, 7.6 h
```

Both failed the criteria written down before they were run: `records/escape_criteria_3d_*.md`.

## 9. Cost measurements

```
python code/benchmark_cost.py --cc1 --preprocessing
python code/benchmark_cost.py --cc1 --inference    # graph mode; --eager reproduces the
python code/benchmark_cost.py --cc1 --report       # superseded eager figures
```

## What this was checked against, 24 December 2026

A clean clone on Linux, with the archive downloaded afresh and its md5 confirmed, rebuilt the maps
for all 36,635 chains in 13 minutes: 117 chains scaled down, 0 skipped, 0.37 GB, the same counts as
the original Windows build. Every per-chain quantity in `index.csv` — atom count, the three
extents, the scale factor, the three eigenvalues, the minimum depth and the split — matched the
original for all 36,635 chains, and the depth maps themselves were byte-identical in every chunk
compared. `build_voxels_192.py --one 154L-A_1` reproduced its 15,373 filled voxels exactly.
`--cc1 --check` gave 29,898 / 3,322 / 3,415 chains and a frequency baseline of 0.2495, and
`--exp2 --check` gave 11,225 / 2,402 / 2,386 and 0.2620: the published values.

One difference, which affects nothing: **which chunk file a chain is stored in can differ between
platforms.** Chain files are taken in sorted order, and 233 chain identifiers differ from another
only in letter case (`3J79-F` and `3J79-f` are different chains), which Windows and Linux order
differently. 74 chains therefore landed in a different chunk, and 1,247 at a different position
within one. Every script reaches a chain through `index.csv`, which records where that build put
it, so nothing downstream sees this; the maps themselves are identical.

## What is not reproducible as written

- Runs before 22 December 2026 were unseeded.
- Wall-clock times depend on the GPU; the ratios between the two models should hold.
- TensorFlow GPU kernels are not bit-wise deterministic here, so a seed fixes the configuration
  and the data order but not the last decimal.
