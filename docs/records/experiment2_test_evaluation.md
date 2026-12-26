# Experiment 2 — the one-pass test evaluation, as it happened

Written 24 December 2026, after the test pass, from the files the runs wrote. Nothing here is
reconstructed from memory: every number is read from a file named below, and every file is in the
deposited archive.

## 1. What was fixed before the test set was read

The split manifest, the five checkpoints and the protocol were all in place, hashed, before any
test chain was scored.

| | |
|---|---|
| Frozen split manifest | `final_audit/split_designG.csv` |
| Its SHA-256, recorded in `final_audit/SHA256SUMS.txt` before training | `4324605744ecf435ef8e9684ffb88cba69148363db7ca55eb336bdf76b0506f6` |
| Re-verified 24 December 2026, after the test pass | identical |
| Protocol | `TRAINING_PROTOCOL.md`, section 6, "Test evaluation — one pass, after everything else" |
| Five-seed validation record, with each checkpoint's hash | `exp2_five_seeds_cc.csv` |

## 2. The five checkpoints

Each hash below was written into `exp2_five_seeds_cc.csv` when that seed's validation run
finished, before the test set was touched. The second column was computed again after the test
pass, directly from the weight files.

| Seed | SHA-256 recorded before the test pass | Re-verified after |
|---|---|---|
| 1 | `d9c0598ffbf3252e2563fde5f2d35a3e1f99e776cc4249c32221f6f131a29a64` | identical |
| 2 | `d38e56d0f60a0a627472aba1e96e7f55d9bad8db30cd21d326e572a7e4248d72` | identical |
| 3 | `c8346c6727c59d2efd6e77b7b7e6b1238ade5144b6af686f3694f42220b414ea` | identical |
| 4 | `c55111f85abcec3ca2d6ae258fd651f62358017e4475be943e0b7c4109ef617c` | identical |
| 5 | `682ca31071621bdfda8a0ba43425310f337705b76958da45e4c1564f97121eff` | identical |

The weights that produced the test scores are therefore provably the weights selected on
validation, with no retraining or reselection between.

## 3. The scored population

From `results/exp2_cc_designG_.../test_scores.npz`, which holds the chain list, the term list, the
predicted scores and the labels for every scored chain.

| | |
|---|---:|
| Chains scored | 2,386 |
| Of those, marked `test` in the frozen manifest | 2,386 (all) |
| Chains scored that the manifest does not mark `test` | 0 |
| Terms in the output layer | 320 |
| Terms with no positive test chain | 14, so Fmax is effectively over 306 |
| Labels a chain, mean | 6.64 |

## 4. The result, per seed

From each run's `test_fmax.csv`.

| Seed | Test Fmax | Best cut-off | Chains | Validation Fmax of the same checkpoint |
|---|---:|---:|---:|---:|
| 1 | 0.29920 | 0.15 | 2,386 | 0.28162 |
| 2 | 0.29460 | 0.13 | 2,386 | 0.27882 |
| 3 | 0.29389 | 0.12 | 2,386 | 0.28055 |
| 4 | 0.29566 | 0.12 | 2,386 | 0.28551 |
| 5 | 0.29156 | 0.09 | 2,386 | 0.27292 |

Mean 0.29498, sample standard deviation 0.00280, reported as **0.2950 +- 0.0028**.

The `test_95` row in each file is empty by design, and the protocol said so in advance: that
column of the benchmark records each chain's identity to the *benchmark's* training set, and
1,624 of these 2,386 chains were themselves in that training set, so the flag measures distance
from a different training set and says nothing about distance from ours. The property that
replaces it is guaranteed by construction and verified in the audit: no test chain reaches 30%
identity to any training chain.

## 5. Baselines

Computed from training-set label frequencies alone, by the independent checker, with the
project's unchanged Fmax definition. Recorded in `final_audit/verification_log.txt` before the
test pass.

| | Fmax | Best cut-off |
|---|---:|---:|
| Frequency baseline, validation | 0.2620 | 0.140 |
| Frequency baseline, test | 0.2686 | 0.140 |
| Random baseline, validation | 0.0403 | 0.005 |
| Random baseline, test | 0.0407 | 0.255 |

## 6. The margins

| | Fmax | Baseline | Margin |
|---|---:|---:|---:|
| Validation, five seeds | 0.2799 +- 0.0046 | 0.2620 | **+0.0178** |
| Test, five seeds | 0.2950 +- 0.0028 | 0.2686 | **+0.0264** |

The test margin is the larger of the two and the seed spread the tighter. We offer no account of
that beyond two observations: validation chose each run's epoch in a regime where validation loss
bottoms by epoch 3 or 4, so it is not a flattered measurement here; and the test chains carry 6.64
labels each against validation's 6.59, which raises their baseline as well as their score.

## 7. What was not done

No model was retrained, no seed was selected and no threshold, architecture or configuration was
changed after any test number existed. The test set was read once. The cut-offs in section 4 are
recorded for reporting only and were not used to make any decision.
