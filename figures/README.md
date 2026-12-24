# figures/

The paper's figures at 600 dpi. Only the PNGs are tracked; the TIFF, PDF and EPS versions that
submission needs are written beside them by the same scripts and are ignored by git.

| figure | what it shows | script |
|---|---|---|
| Fig 1 | the representation: one chain oriented in the box, and its six depth maps | `code/figure_representation.py` (needs the built maps) |
| Fig 2 | the five seeded runs, and what the two representations cost | `code/figures_submission.py --only 2` |
| Fig 3 | the 3D control staying at base rates at 1,000 chains | `code/figures_submission.py --only 3` |
| Fig 4 | which cellular locations are predicted and which are not | `code/figure_categories.py` |
| Fig 5 | the held-out result against its baseline, and why that baseline is not a constant | `code/figure_test_result.py` |
| Fig 6 | what survives when relatedness is removed | `code/figure_experiment2.py` |
| S1–S5 Fig | learning-rate sweeps, the overfit test on eight proteins, the short validation runs, the escape attempt, the voided pilot | `code/figures_submission.py` |
| S6 Fig | an example occupancy grid (needs the built voxel grids) | `code/figures_submission.py --only S6` |

Figs 5 and 6 carry their numbers in the script, transcribed from the recorded outputs and
identical to the tables, so they redraw with no data at all. The rest read `records/`; pass
`--results` to draw your own runs instead. Colour convention throughout: blue is the six depth
maps, red is the 1 Å voxel grid and the baselines.
