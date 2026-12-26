# tables/

The paper's tables, as CSV. Tables 1–7 are built from the logs in `records/` and regenerate from
them; tables 8–12 are the scored outputs of the two test passes and the per-term analyses.

| file | content |
|---|---|
| `table1_five_seeds_cell_location.csv` | Experiment 1's five seeded runs, with mean and sample sd (validation) |
| `table2_computational_cost.csv` | training time, GPU memory, inference time, input size, read time and disk size, both representations |
| `table3_published_comparison.csv` | published Fmax on the DeepFRI split, each marked EXTERNAL with its source, beside ours. Theirs are test figures and ours are labelled with the set they come from |
| `table4_all_training_runs.csv` | every training run in the project with its configuration, including the abandoned and voided ones |
| `table5_scale_ladder_3d.csv` | 8 / 100 / 1,000 / 11,300 training chains, both models |
| `table6_preflight_stages.csv` | every pre-training stage and its measured detail |
| `table7_per_location.csv` | the named cellular locations: validation chains, baseline, average precision and best-threshold F1, mean and sd over five seeds |
| `table8_test_result.csv` | Experiment 1's test pass: five seeds, both baselines, the four identity subsets, and the validation rehearsal |
| `table9_baseline_vs_density.csv` | how the frequency baseline rises with annotation density, measured within the validation set |
| `table10_term_level_test.csv`, `table11_term_level_top.csv` | term-level average precision against each term's own prevalence, on the test chains |
| `table12_experiment2.csv` | Experiment 2, validation and test, five seeds each, with the baselines frozen before training and each seed's margin |

`table12` records Experiment 2's validation frequency baseline as 0.26205, the value in each
run's `status.json` and `training_log.csv`; the paper rounds it to 0.2620.

A number from Experiment 1 is never averaged with one from Experiment 2: their baselines differ,
and only headroom over each split's own baseline is comparable. No published number is set beside
an Experiment 2 figure, because no published method was evaluated on that split.
