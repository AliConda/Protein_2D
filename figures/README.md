# figures/

The paper's figures at 600 dpi, as submitted. Only the PNGs are tracked; the TIFF, PDF and EPS
versions that submission needs are written beside them by the same scripts and are ignored by git.

The file names below are the ones the scripts write, which are the names used throughout the
working package. **They are not the figure numbers of the submitted paper for Figs 3 and 4**: the
per-location figure is Fig 3 and the 3D control is Fig 4. `code/prepare_submission_figures.py`
holds that mapping, and is the script that converted these renders into the submitted `FigN.tif`
files.

| paper | file | what it shows | script |
|---|---|---|---|
| Fig 1 | `Fig1_representation_154L_A` | the representation: one chain oriented in the box, and its six depth maps | `code/figure_representation.py` (needs the built maps) |
| Fig 2 | `Fig2_seeds_and_cost` | the five seeded runs, and what the two representations cost | `code/figures_submission.py --only 2` |
| **Fig 3** | `Fig4_per_location` | which cellular locations are predicted and which are not | `code/figure_categories.py` |
| **Fig 4** | `Fig3_3d_control` | the 3D control staying at base rates at 1,000 chains | `code/figures_submission.py --only 3` |
| Fig 5 | `Fig5_test_result` | the held-out result against its baseline, and why that baseline is not a constant | `code/figure_test_result.py` |
| Fig 6 | `Fig6_experiment2` | the same model on the grouped split, with sequence relatedness reduced | `code/figure_experiment2.py` |
| S1 Fig | `S6_Fig_voxel_grid` | an example occupancy grid (needs the built voxel grids) | `code/figures_submission.py --only S6` |
| not submitted | `S1_Fig_lr_sweeps`, `S2_Fig_overfit_8_proteins`, `S3_Fig_short_validation`, `S4_Fig_escape_attempt`, `S5_Fig_voided_pilot` | learning-rate sweeps, the overfit test on eight proteins, the short validation runs, the escape attempt, the voided pilot | `code/figures_submission.py` |

The supporting information was renumbered late: the occupancy grid is the only supporting figure
in the submission, as S1 Fig. The other five are kept here because the text and the appendices
refer to the measurements they draw. `code/prepare_submission_figures.py` follows that numbering
and writes those five into a `not_submitted/` subfolder, so that none of them can land beside a
submitted file or overwrite `S1_Fig.tif`.

Figs 5 and 6 carry their numbers in the script, transcribed from the recorded outputs and
identical to the tables, so they redraw with no data at all. The rest read `records/`; pass
`--results` to draw your own runs instead. Colour convention throughout: blue is the six depth
maps, red is the 1 Å voxel grid and the baselines.

Three notes on redrawing. The scripts set Liberation Sans, metrically Arial, to meet the
journal's 8 pt minimum; without that font installed matplotlib falls back silently and the text
metrics shift a little. Fig 6's validation baseline is 0.26205 in the script where the shipped PNG
was drawn with 0.2621, the same number rounded: on panel A that is a bar height difference of
5 × 10⁻⁵ of an Fmax axis, well under one pixel, and both print as 0.262. Every figure's numbers come from the records or from constants transcribed
from them, so none of this touches a value.

**Fig 5 was replaced on 26 December 2026**, on the author's decision, with the 8 pt render its
script now produces; the submitted figure was replaced with the same image, so the two still
match. The render it replaced is kept at `superseded/Fig5_test_result_2026-12-23.png`. It was
drawn from the same script before the 24 December typography pass, so its text sits at 6.5 to
7 pt, below the journal's minimum. The two differ in text size, in the canvas that size forces
(4277 x 3540 against 4031 x 3512) and, because larger labels need more room, in how many axis
ticks matplotlib chose: panel A now steps 0.025 from 0.200 rather than 0.02 from 0.20, and panel C
steps 0.05 rather than 0.025. No plotted value, annotation or legend entry differs, and the
script's data block is byte-identical across the change.
