# The five frozen checkpoints

Recorded 23 December 2026, before any test-set evaluation. Nothing below may change; if any
hash differs at evaluation time, the run is void and must be investigated, not repeated.

| seed | file | SHA-256 | bytes | saved |
|---|---|---|---|---|
| 1 | `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed1/best_model.h5` | `a35bd5945efa14a23a9c2a70a8c1236df68b84d44ee440423df4b2c72a58ec71` | 136,477,816 | 2026-12-22 13:39:44 |
| 2 | `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed2/best_model.h5` | `df8162c5b8140945c4c50629ded7e150495606921b7013315483d9141fa5e16a` | 136,477,816 | 2026-12-22 15:08:02 |
| 3 | `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed3/best_model.h5` | `ecef4006ea990cc7ab915e6eb56c802604eaaa563ed42e5d96a6b707b434c8d7` | 136,477,816 | 2026-12-22 17:09:38 |
| 4 | `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed4/best_model.h5` | `9ff2e2d11b1e098afaf6ff5f8cdb88f426326aba573a4f90b39c93a22e388d4c` | 136,477,816 | 2026-12-22 18:00:22 |
| 5 | `results/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed5/best_model.h5` | `4228f4b5571e3e3d8cdbc299ec590a35c63c76339033ea94dd2c6df8ff6326c8` | 136,477,816 | 2026-12-22 19:25:36 |

Copies of all five are in `10_experimental_archive/checkpoints/`.

## The configurations are identical except the seed

All five `settings.json` files were compared key by key. Of 19 keys, exactly one differs: `seed`.

```
run            cc1              task           cc
maps           data/depth_maps_192             n_terms        320
labelled_only  True             hydro          False
norm           group            norm_groups    32
amp            True             batch          32
micro          8                accum          4
lr             0.0001           warmup_updates 0
max_epochs     50               patience       15
weights        34,011,968       train_n        0 (all)
```

Each checkpoint is the weights at that run's best validation epoch, chosen by the stopping rule
in `code/stopping.py`: epochs 27, 28, 45, 20 and 27 respectively.

## Why the re-scored Fmax differs in the fourth decimal for seeds 3 and 4

Re-scoring the saved checkpoints on 23 December reproduced the values recorded during training
exactly for three of the five seeds, and to within 1.4 x 10^-4 for the other two.

| seed | recorded in the training log | re-scored from the checkpoint | difference | cut-off then / now |
|---|---|---|---|---|
| 1 | 0.32909 | 0.32914 | 5 x 10^-5 | 0.08 / 0.08 |
| 2 | 0.34427 | 0.34427 | 0 | 0.10 / 0.10 |
| 3 | 0.33338 | 0.33324 | 1.4 x 10^-4 | 0.05 / 0.04 |
| 4 | 0.33366 | 0.33364 | 2 x 10^-5 | 0.15 / 0.15 |
| 5 | 0.33831 | 0.33831 | 0 | 0.14 / 0.14 |

This is floating-point non-determinism, not a loading fault, for four reasons.

1. **A wrong load cannot be this close.** Loading the wrong weights, the wrong label matrix or the
   wrong chain order moves Fmax by tenths, not by 10^-4. Seeds 2 and 5 reproduce bit for bit, and
   seeds 1 and 4 to 2-5 x 10^-5; a systematic fault would not spare three runs and touch two.
2. **The arithmetic is mixed precision.** The forward pass runs in float16 with float32 weights,
   and cuDNN is free to choose a different convolution algorithm and a different reduction order
   for a different batch layout. Sums of ~11 million float16 products are not associative, so the
   same weights on the same chains can differ in the last few digits of the score.
3. **Seed 3's larger difference is the Fmax grid, not the model.** Fmax is the maximum over
   cut-offs 0.01 to 1.00 in steps of 0.01. For seed 3 the two neighbouring cut-offs 0.04 and 0.05
   are within 1.4 x 10^-4 of each other, so a change of 10^-5 in the underlying scores moves which
   one wins. That the maximum is this flat is a property of the metric worth reporting, not a
   defect: it also means no decision in this paper turns on the fourth decimal.
4. **The spread between seeds is 400 times larger.** The five runs span 0.3291 to 0.3443, standard
   deviation 0.0058. A difference of 10^-4 is 2% of one standard deviation and changes no number
   that appears in the manuscript: the mean is 0.3358 either way, and the standard deviation is
   0.0058 either way.

**Clarification added 2026-12-26, the original text above left as written.** The last sentence of
point 4 is wrong at the fourth decimal, and the rehearsal table further down this file is right.
The re-scored values average 0.33574 and the registered values 0.33570, so both round to 0.3357,
not 0.3358. The reported 0.3358 is the mean of the five training-log values rounded to four
decimals first (0.33576), which is the convention used throughout and the one the manuscript
follows. What point 4 was arguing still holds: a difference of 10^-4 in a single seed is 2% of the
seed-to-seed standard deviation, and the standard deviation is 0.0058 on both the training-log and
the registered values. No reported number changes; only this paragraph's claim about them is
corrected.

**Reported values.** The manuscript uses the values recorded during training, because those are
the numbers the stopping rule actually selected on: 0.3291, 0.3443, 0.3334, 0.3337, 0.3383,
mean 0.3358, sd 0.0058. The re-scored values are kept in
`05_results_statistics/cell_location_categories/seed_fmax.csv` and this difference is stated in
the reproducibility protocol, so that anyone repeating the scoring and seeing 0.3332 instead of
0.3334 knows it is expected.

## Rehearsal on validation, 2026-12-23 01:30 (no test data read)

`final_test_evaluation.py --dry-validation`, run by Amir on the RTX 4090 after he signed the
protocol. All five SHA-256 fingerprints verified OK. Output written to
`results/cc_test_final_DRYRUN`, a separate folder from the test output.

| seed | registered | rehearsal | difference | cut-off then / now |
|---|---|---|---|---|
| 1 | 0.3291 | 0.3292 | +0.0001 | 0.08 / 0.08 |
| 2 | 0.3443 | 0.3443 | 0.0000 | 0.10 / 0.10 |
| 3 | 0.3332 | 0.3334 | +0.0002 | 0.04 / 0.05 |
| 4 | 0.3336 | 0.3337 | +0.0001 | 0.15 / 0.15 |
| 5 | 0.3383 | 0.3381 | -0.0002 | 0.14 / 0.10 |

Mean 0.3357 +- 0.0057 over the five seeds. Every value is inside the 0.001 tolerance the protocol
set for the rehearsal, so the single test pass was released.

Two details worth recording rather than smoothing over:

- **The cut-offs moved for seeds 3 and 5** (0.04 to 0.05, and 0.14 to 0.10) while their Fmax moved
  by 0.0002 or less. This is the flat cut-off grid described in the section above, not a change in
  the weights: the weights are byte-identical by SHA-256, and when the Fmax curve is flat across
  neighbouring cut-offs a rounding difference of 10^-4 is enough to move which cut-off holds the
  maximum. It is the clearest demonstration yet of why the protocol records the cut-off for
  reporting only and makes no decision from it.
- **The random baseline printed 0.0323** where the protocol quotes 0.0321. The 0.0321 came from
  the original measurement in December with an unseeded generator; the evaluation script draws
  from `np.random.default_rng(0)`, so 0.0323 is its own reproducible value and is the one the
  paper will quote. The frequency floor reproduced exactly, 0.2495 at cut-off 0.12.
