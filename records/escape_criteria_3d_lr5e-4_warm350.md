# Success criteria for the 3D run at 5e-4 with warm-up — written BEFORE the run

Registered 2026-12-21, before the run started. Configuration: 1 A voxel grid, 3D ResNet-18,
group normalisation, mixed precision, 4 x 8 = 32 effective batch, seed 1, 10 epochs,
learning rate 5e-4 with 350 updates (one epoch) of linear warm-up from 1e-5. Everything else
unchanged from the 2e-4 run, so any difference is attributable to the rate and warm-up.

Reference points, measured, not assumed:
- frequency floor, validation set: Fmax 0.2495
- frequency floor, training sample: Fmax 0.1899
- the collapsed state at 2e-4: prediction spread 0.00026-0.00092, training loss flat at 0.0706
- the 2D model at 1e-4, for scale: spread 0.0122, valid Fmax 0.2993, training loss 0.0628

## ESCAPED — all four must hold

1. Prediction spread reaches **>= 0.005** and stays there for **3 consecutive epochs**.
   (Ten times the collapsed value, and ~40% of what the 2D model reached.)
2. Best validation Fmax **>= 0.2695**, i.e. at least 0.02 above the floor.
   (The 2e-4 run managed +0.0014, which is nothing.)
3. Training loss falls **below 0.0680** and is still falling over the last three epochs.
   (The base-rate solution sits at ~0.0700-0.0706. Below 0.068 means it is fitting something.)
4. Training Fmax **>= 0.2500**, i.e. at least 0.06 above its own 0.1899 floor.
   (The 2e-4 run peaked at 0.2271.)

## PARTIAL — promising, justifies a longer run rather than a verdict

Spread rises past **0.002** and is monotonically increasing over the last three epochs, OR
validation Fmax passes 0.2595 (+0.01) while training loss is still falling, but not all four
conditions above are met by epoch 10.

## NOT ESCAPED — the configuration is rejected

Spread stays below 0.002, or training loss stalls at or above 0.0690, by epoch 10.

## DIVERGED — a separate failure, not a plateau

Any NaN or infinite loss, validation Fmax falling below 0.20, or the loss rising above its
epoch-1 value. This would mean 5e-4 is too high for the full task even with warm-up, and the
answer would be a lower target rate with a longer warm-up, not more epochs.

## What I will report either way

Training and validation loss, training and validation Fmax, prediction spread, the live learning
rate per epoch, gradient norm and parameter movement measured on the trained weights, GPU peak
memory, spill, and minutes an epoch. The verdict will be stated against these four thresholds as
written, not against thresholds chosen afterwards.

---

# RESULT, scored against the criteria above

Run finished 2026-12-22, `results/voxel3d_cc_group_amp_lr0.0005_ep10_warm350_seed1`.
3.8 hours, 22.6 min an epoch, GPU peak 9,535 MB, no spill in any epoch.

| criterion | threshold | measured | |
|---|---|---|---|
| 1 prediction spread | >= 0.005 for 3 epochs | highest 0.001144 | **FAIL** |
| 2 best validation Fmax | >= 0.2695 | 0.2515 (floor + 0.0020) | **FAIL** |
| 3 training loss | < 0.0680 and falling | lowest 0.06927 | **FAIL** |
| 4 best training Fmax | >= 0.2500 | 0.2547 (floor + 0.0648) | **PASS** |

**VERDICT: NOT ESCAPED.** The rejection condition is met exactly as written - spread stayed below
0.002 and the training loss ended at or above 0.0690. Not DIVERGED: no NaN, no collapse in Fmax,
the loss fell monotonically from epoch 2.

Every measure moved the right way against the 2e-4 run, and none moved far enough:

| | 2e-4 | 5e-4 + warm-up |
|---|---|---|
| lowest training loss | 0.06995 | 0.06927 |
| best training Fmax | 0.2271 | 0.2547 |
| best validation Fmax | 0.2509 | 0.2515 |
| highest spread | 0.000915 | 0.001144 |

Gradients on the trained weights remain healthy: global norm 4.15e-2, 0 of 62 tensors dead,
67.5% of entries non-zero, all 62 move on a step. Nothing is broken.

Measurement caveat, recorded for honesty: the per-epoch `lr` column reads 5.00e-04 for epoch 1
as well, because it samples the rate at the END of each epoch and the 350-update warm-up finishes
within epoch 1. The warm-up did take effect - epoch 1's training loss is 0.167 against 0.117 at a
flat 2e-4, which is what a gentler early rate looks like.
