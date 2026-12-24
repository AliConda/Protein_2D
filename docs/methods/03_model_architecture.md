# Protocol: model architecture

Code: `code/mf_train_nov3d.py` (2D) and `train_voxel_3d.py` (3D), with
`norm_layers.py` and `accum.py` shared by both.

## Depth-map model - 34,011,968 trainable weights

- Three branches, one per pair of opposite views (x-/x+, y-/y+, z-/z+). Each branch is a
  ResNet-18 over a 192 x 192 x 2 input: 7x7 stem, stride 2, then 3x3 max pool stride 2; four
  stages of two residual blocks at widths 64, 128, 256, 512, stride 2 at the first block of each
  stage after the first; global average pooling to 512 numbers.
- A residual block is conv 3x3 - norm - ReLU - conv 3x3 - norm, plus a shortcut (1x1 conv and
  norm when the shape changes), then ReLU.
- The three 512-number vectors are concatenated, dropout 0.5 is applied, and a single dense layer
  with one sigmoid output a term follows (320 for cellular component, 489 for molecular
  function). The output layer is forced to float32 under mixed precision.
- Input scaling: depth divided by 192; a miss stays -1.

## 3D voxel control - 33,324,160 trainable weights

One 3D ResNet-18 over a 192 x 192 x 192 x 1 binary grid, with the same stem (7x7x7 stride 2 plus
max pool), the same stage widths and block counts, global average pooling, dropout 0.5, sigmoid
head. The weight counts differ by 2%, so the comparison is a comparison of representations and
not of capacity.

## Normalisation and batching, and why they are shared

Only eight 192^3 grids fit in 16 GB, so an effective batch of 32 is reached by accumulating four
micro-batches of eight and applying one update. Batch normalisation under that scheme would
standardise over eight examples in the 3D model and 32 in the 2D model, which is a difference
unrelated to the representation. Group normalisation (32 groups, or the largest divisor of the
channel count below 32) uses no batch statistics at all, so accumulation becomes arithmetically
identical to a batch of 32; measured, its output is identical for 8 and 32 examples while batch
normalisation differs by 0.285. Group normalisation and mixed precision are therefore used in
**both** models, from one shared implementation, or in neither.

**Cost of that choice, recorded for honesty:** the earlier 0.3466 cellular-component figure was a
batch-normalisation number and stops being the comparison point. It stays in the record as the
original result; the seeded group-normalisation mean is the baseline.

## Variants in the code, not used in the headline result

Smaller branches (1,114,761 weights), rare-term label weighting (sqrt rarity, capped at 20),
a ray-spacing input, a four-channel hydrophobicity input, and a separate projection-matrix model
(`mf_train_projection.py`). Each is behind a flag; with no flag the behaviour and output folders
are exactly those of the original runs.
