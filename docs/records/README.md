# Historical records

These documents were written while the work was being done, each at the point in the work it
describes: the protocols and audits before the result each one governs was known, and the
Experiment 2 test record immediately after that single pass. They are kept word for word, so
they contain things a finished document would not: absolute paths on the original computer,
folder names from the working package, statements such as "nothing has been trained" that were
true on the day, and the author's first name (Amir is Ali Salimian). They are the evidence of
what was fixed in advance and of what was then measured. For current instructions use
`REPRODUCE.md`.

The first four were written before the result each one governs was known, so they are
instructions, not accounts of what happened; the fifth was written after its evaluation and is a
record of it. `experiment1_test_protocol.md` carries a dated status note at its head saying that
its evaluation has since been carried out, because its body is in the future tense of the day it
was signed.

| file | kind | what it fixed, and when |
|---|---|---|
| `experiment1_test_protocol.md` | protocol, since carried out | how the benchmark test set would be scored, approved 23 December 2026 before it was read; the evaluation it governs was then run once on 23 December and its outputs are in `records/cc_test_final/` |
| `experiment1_frozen_checkpoints.md` | pre-evaluation | SHA-256 of the five Experiment 1 checkpoints, recorded before scoring |
| `experiment2_split_audit.md` | pre-training | the audit of the grouped split, 23 December 2026, before any training on it |
| `experiment2_protocol.md` | pre-training | training, selection and test rules for Experiment 2, fixed before the first seed |
| `experiment2_test_evaluation.md` | completed evaluation | the one-pass test evaluation of Experiment 2, written 24 December 2026 from the files the runs wrote, with the split hash and the five checkpoint fingerprints verified again afterwards |

The criteria for the 3D control, also written before the runs, are
`records/escape_criteria_3d_*.md`.
