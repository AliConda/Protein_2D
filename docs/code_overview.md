# Code overview

What each file is for, and which parts are shared, so a reader can see that the 2D/3D comparison
is matched by construction rather than by assertion.

## Shared by both models - the heart of the matched comparison

| file | what it provides | why it is shared |
|---|---|---|
| `mf_train_nov3d.py` | label reading, the label matrix, the "has a label" test, protein-centric Fmax, the 95% test-chain list, the batch prefetch | `train_voxel_3d.py` imports all of these, so neither model can be scored or split differently |
| `norm_layers.py` | group normalisation for any channels-last input (2D and 3D) | one implementation, so the two models cannot end up with different normalisation |
| `accum.py` | the gradient-accumulation step, with mixed-precision loss scaling | both models reach an effective batch of 32 by identical arithmetic |
| `stopping.py` | the two-phase escape/plateau stopping rule and the frequency floor | the same rule decides when either model may stop |
| `warmup.py` | linear learning-rate warm-up | counted in optimiser steps, i.e. in updates of 32 proteins |

## Input builders

`box_size_check.py` reads the PDB files and measures box requirements.
`build_depth_maps_192.py` is the reference builder; `build_voxels_192.py`,
`build_depth_hydro_192.py` and `build_depth_maps_scaled.py` all import its `rotate()` and its
box arithmetic rather than repeating them, which is what guarantees a chain sits in the same place
in every representation.

## Checking

`preflight.py` runs stages 1-8 of the pre-training protocol and exits non-zero on failure.
`overfit_2d_vs_3d.py` runs stage 6 across both models on the identical 100 chains.
`diagnose_voxel_3d.py` holds the seven diagnostics used on the 3D stall.
`check_trained_health.py` measures gradient norms and parameter movement on trained weights.

## Measurement and reporting

`benchmark_cost.py` (time, memory, storage), `collect_seeds.py` (mean and sd over seeds),
`compare_shortval.py`, `sweep_report.py`, `plot_training_curves.py`,
`monitor_live.py` and `runstatus.py` (live progress), `gpu_watch.py` (the memory-spill line).

## The separate projection representation

`projection_protein.py`, `measure_averaged_03.py`, `build_projection_03.py`,
`build_projection_hydro_03.py` and `mf_train_projection.py` implement a different idea - three
signed-distance matrices rather than six depth maps - which is reported as a comparison. It is
independent of the depth-map pipeline.

## Faults found in this code during the project, and fixed

Recorded because the paper describes them: a learning rate carried across a normalisation change;
a doubly-wrapped mixed-precision loss scaler; loss scaling never applied in the 3D accumulation
step; a second gradient tape that exhausted the GPU on the 3D model; an input builder applied
twice; a pandas column-name collision on the word "update"; and an overfit-test output filename
that omitted the learning rate, so sweep points overwrote each other.
