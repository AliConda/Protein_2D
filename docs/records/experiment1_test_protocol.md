# Final test-set evaluation protocol

> **Status note, added 2026-12-26. The evaluation described below has been carried out and must
> not be repeated.** The chronology is: the molecular-function test pass of 15 December 2026 came
> first, before this protocol existed, and is the reading referred to in the paragraph below. This
> protocol was then written and signed for the cellular-component evaluation, which was carried
> out once on 23 December 2026; its outputs are in `records/cc_test_final/` and its result is
> reported in the paper as 0.2785 +- 0.0184. Everything from here down is the instruction exactly
> as it was written beforehand, in the future tense of that moment, and is kept as the evidence of
> what was fixed in advance. It is not a pending instruction: **the test set is not to be read
> again.**

**Written before the test set is touched, and not to be departed from afterwards. The test set
has been read exactly once in this project (molecular-function run 1, 2026-12-15). Nothing below
runs until Amir says so in writing.**

## 1. What is frozen, before anything is read

The five checkpoints below are the only models that will be scored. They were selected on
validation Fmax during training on 22 December 2026, and nothing about them changes now. Each is
the `best_model.h5` of its run folder, `cc_nov3d_run1_group_amp_micro8_lr0.0001_seed<N>`, and
each is 136,477,816 bytes.

| seed | best epoch | validation Fmax | SHA-256 of `best_model.h5` |
|---|---|---|---|
| 1 | 27 | 0.3291 | `a35bd5945efa14a23a9c2a70a8c1236df68b84d44ee440423df4b2c72a58ec71` |
| 2 | 28 | 0.3443 | `df8162c5b8140945c4c50629ded7e150495606921b7013315483d9141fa5e16a` |
| 3 | 45 | 0.3334 | `ecef4006ea990cc7ab915e6eb56c802604eaaa563ed42e5d96a6b707b434c8d7` |
| 4 | 20 | 0.3337 | `9ff2e2d11b1e098afaf6ff5f8cdb88f426326aba573a4f90b39c93a22e388d4c` |
| 5 | 27 | 0.3383 | `4228f4b5571e3e3d8cdbc299ec590a35c63c76339033ea94dd2c6df8ff6326c8` |

Configuration, identical across all five and unchanged from training: six depth maps from
`data/depth_maps_192`, three ResNet-18 branches (34,011,968 weights), group normalisation (32
groups), mixed precision, 320 cellular-component outputs, sigmoid.
Each file's SHA-256 was recorded on 23 December 2026, before anything was read, in
`../10_experimental_archive/FROZEN_CHECKPOINTS.md`, together with a key-by-key comparison of the
five `settings.json` files showing that of 19 settings exactly one differs: the seed. The
evaluation script re-checks all five hashes and refuses to run if any has changed, so the paper
can state that the weights scored are the weights trained.

Re-scoring the checkpoints on 23 December reproduced the training-log Fmax exactly for seeds 2
and 5 and to within 1.4 x 10^-4 for the others, a mixed-precision rounding effect explained in
the same file. The validation values above are the training-log values and do not change.

## 2. What is read, exactly once

The 3,415 chains of `data/raw/GeneOntology/test/`, all of which carry a cellular-component
label. The archive's `<95%` column lists 3,416 chains; 5JM5-A has no structure file (see
`../09_data_documentation/05_dataset_discrepancy_report.md`), so the population is 3,415 and the
paper says so.

The run reads the test maps once, writes the scores, and stops. There is no second pass, no
"let us just try", and no change to any model afterwards. If a bug is found in the scoring code
after the fact, the fix is re-run and **both** numbers are reported, with the reason.

## 2a. The label pipeline, and why the label density differs

Added 23 December 2026 at Amir's request, and established **without reading any test label**:
from the construction code and from the training and validation rows only.

### The pipeline is shared, and cannot differ by split

There is one annotation file, `nrPDB-GO_annot.tsv`, parsed once by `read_mf_labels()` in
`mf_train_nov3d.py`. That function builds a single chain-to-terms dictionary for every chain in
the file in one pass; **the split never enters it**, and there is no branch anywhere in the code
that treats train, validation and test differently. Specifically:

- **Ontology version.** Whatever release the benchmark authors used when they built the archive.
  It is fixed inside the file: the 320 cellular-component term ids are read from line 10 of that
  same file, so the ontology, the term list and the per-chain labels are all one artefact and
  cannot drift apart between splits. We never query a live Gene Ontology release, so no version
  skew is possible.
- **Hierarchical propagation.** We apply none. The file arrives already propagated, and this was
  checked on the **training** chains alone: of 186 training chains annotated *nucleolus*, 186
  also carry *nuclear lumen* and *nucleus*; of 722 with *nuclear lumen*, 722 carry *nucleus*; of
  1,697 with *ribosome*, 1,697 carry *non-membrane-bounded organelle*; of 310 with *inner
  mitochondrial membrane*, 310 carry *mitochondrion*; of 213 with *viral envelope*, 213 carry
  *virion*; of 1,348 with *plasma membrane*, 1,348 carry *cell periphery*. Seven of seven
  testable ancestor relations hold at 100%, so propagation is already in the data, applied by
  the benchmark authors to the whole file at once.
- **Mapping and filtering to the 320 terms.** `label_matrix()` sets a 1 for a term only if that
  term is in the 320-term list and ignores anything else. On training and validation chains this
  filter removes nothing at all: labels per labelled chain are 5.24 and 5.21 both before and
  after filtering. The term list is identical for every split because it is read once.
- **Missing and duplicate annotations.** A chain absent from the file gets an empty list; a chain
  present but with an empty cellular-component field gets an empty list; either way `labelled()`
  excludes it, and unlabelled chains are excluded from training, from validation and from the
  score. Duplicates cannot inflate anything: `label_matrix()` assigns `Y[i, j] = 1`, so a term
  repeated in a row sets the same cell twice.

### The comparison in section 4 was not like for like

The figure of 2.04 labels a chain for validation is counted over **all 3,323 listed validation
chains**, including the 61% that carry no cellular-component label at all. Counted the way the
test figure is counted, over labelled chains only, validation carries **5.21** labels a chain and
training **5.24**. Roughly half of the apparent gap is that denominator.

### What remains, and how it will be settled

After that correction the recorded test figure of 11.71 is still about twice the validation
figure of 5.21. That recorded figure comes from an index pass made on 16 December and its exact
definition is not documented, so **it is treated here as provisional**. The evaluation script
recomputes label density from `label_matrix()`, the same function used for validation, and writes
it to `summary.json` as `labels_per_chain`; that recomputed number is what the paper will report,
beside 5.21 for validation.

The most likely explanation, stated as a hypothesis and not as a finding: the benchmark's test
set is a curated evaluation set, and **100% of its chains carry a cellular-component label
against 37.8% of training chains**. A selection that keeps only annotated chains favours
well-studied proteins, and a well-studied protein sits deeper in the ontology, so propagation to
ancestors yields more terms a chain. This is consistent with the counts we can see without
touching the test labels, but it is not verified, and the paper will say so rather than assert a
cause. What the paper will assert is the part that is established: both sides went through the
same file, the same parse, the same term list and the same filter, so the difference is a
property of the benchmark's own construction and not of our processing.

### Why it matters for the result

A higher label density raises the frequency floor, which is why section 4 computes that floor on
the test set itself rather than reusing the validation figure of 0.2495. The test Fmax must be
read against the test floor, and the paper will print them together.

## 3. The metric

The same `fmax()` the validation numbers used, imported from `mf_train_nov3d.py`, unchanged:
protein-centric Fmax over cut-offs 0.01 to 1.00, precision averaged over chains that predicted at
least one term, recall over all chains with at least one label.

**The cut-off at which Fmax occurs is part of the metric, and is recorded for reporting only.**
It is an output of the predefined calculation, not an input to any decision. It will not be used
to modify a model, to select or weight a seed, to choose which subset or which figure to show, or
to make any later modelling choice. It is reported per seed because Fmax is defined as a maximum
over cut-offs and a reader is entitled to know where that maximum fell; nothing in the paper
depends on it. The five validation cut-offs (0.08, 0.10, 0.04, 0.15, 0.14) differ from each other
already, which is itself the reason to report them rather than to act on them.

Also recorded, from the same scores, at no extra cost:

- the cut-off at which Fmax occurred, per seed;
- average precision per term, computed by the same functions the validation analysis used
  (imported from `cc_category_analysis.py`), written as `per_term.csv`;
- the number of chains and labels actually scored.

## 4. The baselines, measured on the test set with the same code

Both are computed from **training-set** label frequencies only, so neither uses test information
to fit anything:

1. **Frequency floor**: every chain scored with each term's frequency in the 11,300 labelled
   training chains. On validation this is 0.2495.
2. **Random scores**: a fixed seed (0), as on validation, where it gives 0.0321.

Reporting the test number without both baselines beside it would be misleading, because the test
chains carry more labels each than the validation chains do (section 2a: 5.21 a labelled
validation chain, and a test figure recorded as 11.71 that the run will recompute), so the floor
will sit elsewhere. The floor is therefore computed on the test chains with the same code, and
printed beside the result.

## 5. How the result is reported, decided now rather than after seeing it

- **Primary number**: mean and sample standard deviation of test Fmax over the five seeds, with
  all five individual values, next to the validation mean of 0.3358 +- 0.0058 and both baselines.
- **The five seeds are reported whatever they say.** No seed is dropped, and no "best seed"
  figure appears anywhere in the paper.
- **No ensemble** of the five is reported as the headline. If an ensemble is computed it is an
  extra line, clearly labelled, never the main result.
- The published comparison (GearNet-Edge 0.450, 3DCNN_MQA 0.305 and the rest of table 3) is test
  against test for the first time, and the paper says plainly that those models were tuned by
  their authors on this benchmark while ours was tuned on validation only.
- **If the test number is well below the validation number**, that is the result and it is
  published as such, with the entry-level overlap and the label-density difference offered as
  explanations, not as excuses.
- The run writes `results/cc_test_final/`: per-chain scores, per-seed Fmax, the baselines, the
  per-term table, the checkpoint hashes, and the date.

## 6. What is NOT done with the test set

- No model selection, no threshold tuning, no architecture or hyper-parameter choice, no early
  stopping, no seed selection. All of those were settled on validation and are frozen above.
- The 3D voxel control is **not** scored on the test set: it failed its pre-specified criteria
  on validation and never reached a state worth testing. The paper says that explicitly instead
  of showing a test number for it.
- **The stricter identity subsets are reported in full, all four, whatever they say.** This is
  fixed here, before any test score exists, and is not revisited afterwards.

  They are not constructed by us. The archive ships `nrPDB-GO_test.csv`, which lists every test
  chain with five binary columns, `<30%`, `<40%`, `<50%`, `<70%` and `<95%`. A 1 in a column
  means that chain's sequence identity to **any training sequence** is below that percentage, as
  computed by the benchmark's authors when they built the split. We read those columns as masks
  over the chains we score and compute nothing ourselves, so the subsets are exactly the ones
  every other paper on this split uses. The thresholds are therefore 30%, 40%, 50% and 70%
  maximum sequence identity to the training set, and `<95%` is the full test set.

  The subsets are nested, each containing the one above it, and they hold, among the chains that
  have a depth map and a cellular-component label:

  | subset | chains | share a PDB entry with a training chain |
  |---|---|---|
  | <30% | 1,717 | 271 (15.8%) |
  | <40% | 1,937 | 291 (15.0%) |
  | <50% | 2,199 | 311 (14.1%) |
  | <70% | 2,733 | 356 (13.0%) |
  | <95% (all) | 3,415 | 440 (12.9%) |

  All four subsets, plus the full set, get the same treatment: mean and sample standard deviation
  of Fmax over the same five seeds, from the same single pass, with the individual seed values.
  No subset is dropped, re-weighted or relegated to the supplement on the basis of its result.
- **Entry-level overlap, measured 23 December before scoring:** 440 of the 3,415 test chains
  (12.9%) come from a PDB entry that also contributed a training chain, against 348 of 1,298
  (26.8%) on validation. The test set is therefore the *less* contaminated of the two, which
  means a drop from validation to test cannot be explained by overlap. Per subset the overlap is
  15.8% (<30%), 15.0% (<40%), 14.1% (<50%), 13.0% (<70%).

## 7. The command, for when it is approved

```
python code/final_test_evaluation.py --approved "Amir, <date>"
```
One command, written in advance (`code/final_test_evaluation.py`). Everything in it that does
not need a GPU has been exercised against the **validation** set: the five hashes verify, the
population comes out at 1,298 chains and 11,300 training chains, the frequency floor reproduces
0.2495 exactly, the identity-subset masks build, and the script refuses to start without
`--approved` before it imports anything. The GPU half could not be exercised from here, so the
first action on the day is

```
python code/final_test_evaluation.py --dry-validation
```

which runs the identical path on validation, writes to `results/cc_test_final_DRYRUN/`, and must
print 0.3291, 0.3443, 0.3332, 0.3336, 0.3383 - the re-scored values of 23 December, which differ
from the training-log values in the fourth decimal for seeds 3 and 4 for the reason given in
`../10_experimental_archive/FROZEN_CHECKPOINTS.md`. Anything further from those than 0.001 means
something is wrong and the test set is not read that day. Only if the rehearsal passes is the
real command run. It
verifies the five SHA-256 hashes, loads the test labels, scores each checkpoint once, computes
both baselines from training frequencies, writes everything to `results/cc_test_final/`, and
stops. Without `--approved` it refuses to start. It never writes to any existing folder, and it
contains no branch that re-runs, re-selects or re-trains anything.

`--force` exists in the training script because that code refuses to read the cell-location test
set without it. That refusal stays in the code afterwards.

## 8. Approval

Written 2026-12-22. Checkpoint fingerprints and overlap measurements added 2026-12-23. Label
pipeline (section 2a), the reporting-only status of the Fmax cut-off (section 3) and the
identity-subset construction (section 6) documented 2026-12-23 at Amir's request, with no change
to the checkpoints, the model configuration or the evaluation procedure.

**Approved by: Amir, 2026-12-23.** His words, in the project chat at 01:28 UTC: "I'm happy with
the protocol... Please proceed with the final test-set evaluation exactly as documented, using
the five frozen checkpoints and the agreed one-pass procedure. The test set must remain untouched
until the validation rehearsal passes. If it passes, run the final evaluation and report all five
seeds, the mean and standard deviation, the baselines, and all four identity subsets as
specified. Do not retrain, tune, select seeds, or change anything based on the test results."

The approval string passed to the script is therefore `--approved "Amir, 2026-12-23"`, and it is
recorded in `results/cc_test_final/summary.json`.

Order of execution, fixed by that approval:

1. `python code/final_test_evaluation.py --dry-validation` - reads no test data. It must print
   0.3291, 0.3443, 0.3332, 0.3336 and 0.3383 (the re-scored validation values; the training-log
   values differ in the fourth decimal for seeds 3 and 4, as section 1 explains). If any value
   differs beyond that, the test set is not read and the run stops.
2. Only then `python code/final_test_evaluation.py --approved "Amir, 2026-12-23"`, once.

Nothing in `results/cc_test_final/` existed before this line was filled in.
