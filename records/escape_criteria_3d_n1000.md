# "Learns meaningfully" at 1,000 chains — written BEFORE the run

Registered 2026-12-22, before the run started. This is the FINAL diagnostic on the 1 A, 192-cube
3D configuration. If it fails, investigation of this configuration stops: no further rates, no
architecture changes, no resolution experiments.

## The subset, by a fixed stated rule

`tr.sample(n=1000, random_state=1).sort_index()` on the label-filtered training index. A seeded
random sample rather than the first 1,000, so it is representative of the full set rather than an
artefact of index order. Verified against the full 11,300:

- label-frequency correlation **0.9928**
- largest single-term frequency difference **0.0245**, mean difference **0.00244**
- **302 of 320** terms present (the full set has all 320)

The chain list is saved at `results/subset_1000_seed1.csv`. The validation set is unchanged:
the same 1,298 held-out chains, which share no chain with the subset.

## Configuration — unchanged from the run it follows

1 A occupancy grid, 192 cube, 3D ResNet-18, group normalisation, mixed precision,
4 x 8 = 32 effective batch, Adam, learning rate 5e-4 with 350 updates of linear warm-up, seed 1.
Only the number of training chains differs.

## Reference points, measured on this subset, not assumed

- frequency floor on the 1,000-chain training subset: Fmax **0.2408**
- frequency floor on the validation set, from this subset's frequencies: Fmax **0.2467**
- the collapsed state at full scale: spread 0.0004-0.0011, training loss stalled at 0.0693
- the 100-chain run that succeeded: training Fmax 1.000, spread 0.057, training loss 0.0118

## LEARNS MEANINGFULLY — all three must hold

1. Prediction spread reaches **>= 0.005** and holds for **3 consecutive epochs**.
2. Training loss falls **below 0.0620**. The base-rate solution sits at ~0.069; the full-scale run
   stalled at 0.0693 and the 2D model reached 0.0628.
3. Training Fmax reaches **>= 0.3408**, at least 0.10 above this subset's own 0.2408 floor.
   At full scale it managed +0.065; +0.10 is an unambiguous margin.

Validation Fmax is recorded and reported but is **not** a gate. With only 1,000 training chains,
weak generalisation to 1,298 held-out chains is expected even if the model learns; the question
asked here is whether it can fit 1,000 proteins in a protein-specific way at all.

## FAILS TO LEARN MEANINGFULLY — investigation stops

Any of the three unmet by the end of the budget. In particular, spread below 0.005 or training
loss at or above 0.0620 means the 1 A grid is rejected and the project moves to the depth-map
side, as agreed.

## Budget

Up to 100 epochs. At 1,000 chains an epoch is 31 updates of 32 proteins, so 100 epochs is about
3,100 updates and 100 passes over the subset. For comparison the 100-chain run that succeeded got
600 updates and 192 passes; the full-scale run that failed got 3,530 updates but only 10 passes.
The escape-aware stopping rule cannot end the run early while predictions are still collapsed, so
a failure will use the whole budget rather than being cut short.

## What will be reported either way

Training and validation loss, training and validation Fmax, prediction spread, the gradient norm
and parameter movement measured on the trained weights, GPU peak memory, spill and epoch time.
The verdict will be stated against these three thresholds as written.

---

# RESULT, scored against the criteria above

Run finished 2026-12-22, `results/voxel3d_cc_group_amp_lr0.0005_ep100_warm350_n1000_seed1`.
All 100 epochs used, 3,200 updates, 100 passes over the subset. 7.6 hours, 4.54 min an epoch,
GPU peak 9,508 MB, no spill in any epoch.

| criterion | threshold | measured | |
|---|---|---|---|
| 1 prediction spread | >= 0.005 for 3 epochs | highest 0.005345, at epoch 1 only | **FAIL** |
| 2 training loss | < 0.0620 | lowest 0.06572 | **FAIL** |
| 3 training Fmax | >= 0.3408 | 0.2478 (floor + 0.0070) | **FAIL** |

**VERDICT: FAILS TO LEARN MEANINGFULLY.** All three unmet.

On criterion 1: the spread did touch 0.005345, but at epoch 1 alone - the untrained model, before
it collapsed. By epoch 2 it was 0.001213 and by epoch 5 it was 0.000116. The three-consecutive-
epoch requirement was registered precisely to stop a pre-collapse artefact counting as an escape.
It never came back: the highest value after epoch 1 was 0.001213, four times short of the bar, and
the run ended at 0.000847.

Secondary, not a gate: best validation Fmax 0.2632 at epoch 52, 0.0165 above the 0.2467 floor.

Gradients on the trained weights remain healthy: global norm 4.44e-2, 0 of 62 tensors dead,
79.5% of entries non-zero, all 62 move on a step.

## What this settles

The 1 A, 192-cube occupancy grid fails at 1,000 chains as it failed at 11,300, across three
learning rates and with warm-up, while the identical machinery fits 100 chains perfectly and the
six-view depth-map model on the same chains reaches validation Fmax 0.2993. Dataset size is not
the obstacle and neither is the optimiser: between 100 and 1,000 chains the representation stops
being learnable by this network.

Per Amir's decision of 2026-12-22, investigation of this configuration ends here. No further
learning-rate work, no architecture changes, no resolution experiments.
