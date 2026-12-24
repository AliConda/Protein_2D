# Experiment 2 — frozen training and evaluation protocol

Split approved by Amir on 23 December 2026: **Design G, 1,000-chain cap**. This document is the
frozen configuration. Nothing below may change once the first seed starts; if anything does
change, the runs are void and are re-done, not patched.

**Status: nothing has been trained.** The pre-training protocol has not yet been run.

---

## 1. The split is frozen

`experiment2_grouped_split/frozen/` holds the approved split and everything needed to rebuild it.
`SHA256SUMS.txt` in that folder records every hash.

| File | SHA-256 |
|---|---|
| `split_designG.csv` | `4324605744ecf435ef8e9684ffb88cba69148363db7ca55eb336bdf76b0506f6` |
| `build_split_designG.py` | `c2a01294125e6d1be87d2af449e14f5adf861d40fea3910dc44a6d6f23c38fdd` |
| `verify_split.py` | `083b054cf0daeea77ac0ba6f3ad30a7bf6e25a2f0804e5a78d842ff0219a5345` |
| `make_similarity_graph.sh` | `a08c8a7299ae54cd16948547de2d08ad875cabc20809b033bee97a8db9d0a7b3` |
| `per_term_prevalence_designG.csv` | `432d5d98b26f6c87cf78807c8bda5e68fe9930eaef39959efd960b66b2333c71` |
| `split_designG_refused_entries.txt` | `a2e3d18d40c5cbbc82ccaaed07ef0cf0adb3892945098d0d8f41fb99ba3c723e` |
| `verification_log.txt` | `6dd5849fceb97facf32076831a8e8c81e60dca08c113dd000a04b726cc2d544b` |
| `cap_sensitivity.csv` | `4da9c4bda8718272fbdf5f16330eb304b47790a554abaa832f35494b950f9e1d` |

**The training code enforces this.** `mf_train_nov3d.py --exp2` hashes `split_designG.csv` on
every run and stops with an error if it differs from the value above, and stops again if the split
sizes are not exactly 11,225 / 2,402 / 2,386. A run therefore cannot quietly train on a different
split from the one approved.

| Split | Chains | Mean labels | Median | Frequency floor | Random |
|---|---:|---:|---:|---:|---:|
| train | 11,225 | 6.62 | 4.0 | — | — |
| valid | 2,402 | 6.59 | 4.0 | 0.2620 | 0.0403 |
| test | 2,386 | 6.64 | 4.0 | 0.2686 | 0.0407 |

Both baselines come from training-set frequencies only and were computed and recorded **before**
any model was trained. They are not to be recomputed after the fact.

## 2. Experiment 1 is untouched

The DeepFRI/GearNet split, its five checkpoints, its logs and all its reported numbers stay exactly
as they are. Experiment 2 writes only to `results/exp2_cc_designG_*`.

Verified: `code/mf_train_nov3d.py` was backed up as
`mf_train_nov3d.backup_before_exp2_2026-12-23.py` and `preflight.py` as
`preflight.backup_before_exp2_2026-12-23.py` before being patched. Every change is additive and
guarded by `RUN == "exp2"`. As a regression check, `--cc1 --check` was re-run after patching and
reproduces Experiment 1 exactly: 29,898 / 3,322 / 3,415 chains, 1.98 and 2.04 labels per chain,
frequency floor 0.2495, random 0.0321 — the recorded values.

The two experiments are reported separately and their scores are never combined or averaged.

## 3. The model: unchanged from Experiment 1

Taken from `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed1/settings.json`, the configuration
of the five seeded Experiment 1 runs. Nothing here is altered.

| | |
|---|---|
| Input | six-view depth maps, `data/depth_maps_192`, 192 × 192, depth / 192, miss stays −1 |
| Channels | 2 per branch (depth from each opposing face). No hydrophobicity channel. |
| Architecture | 3 ResNet-18 branches, widths 64-128-256-512, blocks 2-2-2-2, large stem, merged, dropout 0.5 |
| Weights | **34,011,968** |
| Normalisation | group normalisation, 32 groups |
| Precision | mixed (`mixed_float16`) |
| Outputs | 320 sigmoid, cellular-component terms |
| Loss | binary cross-entropy, unweighted |
| Optimiser | Adam, learning rate **1e-4**, constant, no warm-up |
| Batch | effective 32 = 4 accumulation steps of micro-batch 8 |
| Epoch cap | 50 |
| Chains used | labelled only — every chain in this split carries a label, so this is all 11,225 |
| Fmax | the project's unchanged `fmax()`, threshold sweep, same code as Experiment 1 |

## 4. Seeds

**Five runs, seeds 1, 2, 3, 4, 5** — the same five integers as Experiment 1, fixed now. The seed
sets weight initialisation, dropout and shuffling (`set_seeds`), and the per-epoch shuffle is
derived as `seed * 10000 + epoch` so a restart reshuffles identically.

No seed may be added, dropped or replaced after the runs begin. All five are reported with mean
and sample standard deviation whatever they say. No best-seed headline and no ensemble.

## 5. Checkpoint selection

* Selection metric: **validation Fmax**, computed on the 2,402 new validation chains each epoch.
* The epoch with the highest validation Fmax is saved as `best_model.h5`; that is the checkpoint,
  chosen before the test set is ever read.
* Stopping rule: the project's escape-aware rule in `code/stopping.py`, unchanged. Phase 1 refuses
  to stop until validation Fmax beats the frequency floor by at least 0.01 and the between-protein
  prediction spread reaches ten times its own minimum. Phase 2 stops when the best validation Fmax
  has not improved by more than 0.002 for 15 epochs **and** the trend over those 15 is not rising.
  The floor is computed from the training frequencies of this split at run time, so it is 0.2620
  automatically — nothing is hard-coded.
* A run that hits the 50-epoch cap while still improving is logged as "budget reached, still
  improving — NOT converged" and reported that way.
* Per epoch the log records train and validation loss, train and validation Fmax, best cut-off,
  prediction spread, gradient norm, learning rate, epoch time, peak GPU memory and spill.

## 6. Test evaluation — one pass, after everything else

1. All five seeds finish and their validation results are reported to Amir.
2. The five `best_model.h5` files are frozen and their SHA-256 hashes recorded in writing first.
3. Only then is the test set read, once, with `--exp2 --final-test`. Without that flag the code
   refuses to score it; the flag exists so that no routine command can touch it by accident.
4. Reported: each seed's test Fmax, the mean, the sample standard deviation, and the frozen
   frequency and random baselines of section 1, on the same split.
5. The test set does **not** influence model selection, cut-off selection, hyperparameters, seed
   selection, the stopping rule or which runs are reported. The cut-off is whatever the Fmax sweep
   gives on the test set itself, as in Experiment 1, and no cut-off is carried over or tuned.
6. The "<95% identity" subset of `nrPDB-GO_test.csv` describes the benchmark's own test chains and
   has no meaning here, so it is not reported; only the full 2,386-chain test set is scored.
7. Fourteen of the 320 terms have no test chains (section 5 of the final audit), so test Fmax is
   effectively over the 306 terms present. This is stated with the number, not silently.

Scores from Experiment 2 are never compared directly with the published DeepFRI/GearNet benchmark
numbers, and the write-up says so explicitly. Against Experiment 1, only headroom over each
split's own frequency floor is comparable, because the floors differ (0.2686 here, 0.3177 there).

## 7. Pre-training validation protocol — runs first

The project's standing rule applies: the training data has changed, so stages 1–8 are re-run on
the new training set and reported to Amir **before** any full run is proposed.
`code/preflight.py --exp2` does this, with the 100 overfit chains drawn from the new training set.

Stages: input sanity, forward pass, loss finite and correct, gradients flow through every weight
tensor, weights actually change after an optimiser step, overfit 100 chains, prediction diversity,
short validation run. Expected cost about one hour.

## 8. The exact cells

Run in order, in `Nvidia_CUDML`. Nothing here trains anything until step 3.

```
# 1. confirm the split loads, the hash matches and the baselines are what the audit says
#    (seconds, no GPU) - expect train 11,225 / valid 2,402 / test 2,386 and floor 0.2620
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --check

# 2. the pre-training protocol, stages 1 to 8, on the new training set (about 1 hour)
%run "F:/Protein Research/code/preflight.py" --model 2d --exp2 --norm group --amp --micro 8 --lr 1e-4 --stages 1,2,3,4,5,6,7,8

#    -> send me the output. Nothing below starts until you have seen stages 1-8 pass.

# 3. the five seeds, one at a time, about 1.4 hours each (7 hours in total)
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 1 --train
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 2 --train
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 3 --train
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 4 --train
%run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 5 --train

# 4. NOT YET - only after the five validation results are reported and the checkpoints hashed
# %run "F:/Protein Research/code/mf_train_nov3d.py" --exp2 --norm group --amp --micro 8 --lr 1e-4 --seed 1 --test --final-test
```

Results go to `results/exp2_cc_designG_group_amp_micro8_lr0.0001_seed1` … `_seed5`.

Expected cost, from Experiment 1's measured 1.99 minutes per epoch on the same maps and network:
about 1.4 hours per seed and 7 hours for all five, at roughly 2 GB of GPU memory, no spill. The
training set is 11,225 chains against Experiment 1's 11,300, so the per-epoch time should be
within a few per cent of the same.

## 9. What changed in the code, and where

| File | Change |
|---|---|
| `code/mf_train_nov3d.py` | added the `exp2` run entry, `EXP2_MANIFEST` constants, `apply_exp2_split()` called from `read_index()`, the `--final-test` guard, and two `RUN == "exp2"` guards around benchmark-only output. Backup: `mf_train_nov3d.backup_before_exp2_2026-12-23.py` |
| `code/preflight.py` | accepts `--exp2`, selects the `exp2` run, tags its report file. Backup: `preflight.backup_before_exp2_2026-12-23.py` |
| `experiment2_grouped_split/code/patch_exp2.py`, `patch_exp2_part2.py` | the two patches, idempotent and re-runnable, so the change is auditable rather than a silent edit |

No other file in `code/` was modified. Nothing in `results/`, `models/` or `publication/` was
written to.
