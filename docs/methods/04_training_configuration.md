# Protocol: training configuration

The exact configuration of the five headline runs is in each run's own `settings.json`
(`records/cc_nov3d_run1_group_amp_micro8_lr0.0001_seed[1-5]/settings.json`).
It reads:

```json
{"seed": 1, "norm": "group", "norm_groups": 32, "amp": true, "micro": 8, "accum": 4,
 "batch": 32, "lr": 0.0001, "warmup_updates": 0, "train_n": 0, "max_epochs": 50,
 "patience": 15, "run": "cc1", "task": "cc", "n_terms": 320, "labelled_only": true,
 "hydro": false, "weights": 34011968, "maps": "data/depth_maps_192"}
```

- **Loss**: binary cross-entropy over all 320 outputs, unweighted.
- **Optimiser**: Adam. Learning rate 1e-4 for the depth-map model, flat (no warm-up, no decay).
  The voxel model used 2e-4 and 5e-4 with 350 updates of linear warm-up, chosen from its own
  sweep; the two models do **not** share a rate, and the sweep is the evidence for that.
- **Batch**: 32 effective, as four micro-batches of eight, for both models.
- **Precision**: mixed precision (float16 maths, float32 weights, float32 output) with loss
  scaling applied in the accumulation step.
- **Epochs**: up to 50, one pass over the 11,300 labelled training chains an epoch
  (354 updates). Checkpointed every epoch, so an interrupted run resumes.
- **Model selection**: the weights of the epoch with the best validation Fmax.
- **Seeds**: 1 to 5, each fixing Python, NumPy and TensorFlow randomness - weight
  initialisation, dropout and the shuffling order, which is re-seeded per epoch so a restarted
  run shuffles as it would have.
- **Data order**: chunks of 100 chains are visited in random order, 20 chunks (about 2,000
  chains) are read together and shuffled, and batches are drawn from that pool, so batches mix
  chunks. Reading runs on a background thread behind the GPU.

## Stopping rule

Two phases (`code/stopping.py`):

1. **Escape.** No stop is allowed until the best validation Fmax beats the measured no-skill
   floor by at least 0.01 **and** the between-protein prediction spread has risen to ten times
   its own lowest recorded value. Patience does not count during this phase.
2. **Plateau.** After escape, stop when the best validation Fmax has not improved by more than
   0.002 for 15 epochs **and** the least-squares trend through the last 15 values is not rising.

A run that hits the 50-epoch cap while still improving is logged "budget reached, still
improving - NOT converged". Replayed against the earlier 3D pilot, this rule refuses to stop at
the epochs where the old patience rule did.

## Learning-rate sweeps behind the chosen rates

100 chains, 600 updates a point, no early stopping, one file per point
(`records/sweep_lr_100_u600.csv`): the depth-map model reaches a
perfect fit at 3e-5, 5e-5, 1e-4 and 3e-4; the voxel model reaches 0.809, 0.885, 0.795 and 0.828
at 1e-4, 2e-4, 3e-4 and 5e-4 and was still improving at every rate. The honest reading recorded
at the time is a **working band** of 2e-4 to 5e-4 for the voxel model, not an optimum, because
each point is a single run and the spread between neighbouring rates is within run-to-run noise.

## Hardware and environment

One NVIDIA GeForce RTX 4090 Laptop GPU, 16,376 MiB; TensorFlow 2.10 on Windows. Peak GPU memory, spill to system RAM, median step time and data-read
time are logged every epoch. This machine silently backs part of an allocation with system RAM
instead of failing when the card fills, running about four times slower, so the spill line is
computed at startup from the memory actually free and every epoch records whether it was crossed.
No epoch of any run reported here spilled.
