# Protocol: evaluation metric and the Fmax implementation

## The implementation, exactly as used

`fmax(Y, P)` in `code/mf_train_nov3d.py`. Both models import this one function,
so neither can be scored differently.

```
keep = chains with at least one true label          # unlabelled chains excluded
for t in 0.01, 0.02, ... 1.00:
    pred      = score >= t
    precision = mean over chains that predicted at least one term of (correct / predicted)
    recall    = mean over ALL kept chains of (correct / true labels)
    F         = 2 * precision * recall / (precision + recall)
Fmax = the largest F, and the cut-off that produced it is reported alongside it
```

Points a reviewer will ask about, answered here rather than left implicit:

- **Protein-centric, not term-centric.** Precision and recall are averaged over proteins, as in
  DeepFRI and CAFA, not over terms.
- **Precision is averaged only over chains that predicted something**, recall over all kept
  chains. This is the CAFA convention and it matters at high cut-offs, where few chains predict
  anything.
- **Cut-off grid** is 100 steps of 0.01. A finer grid would move Fmax slightly; the grid is
  identical for every model and baseline reported here.
- **No GO hierarchy propagation** is applied: labels are used as the annotation file gives them.
  The file is already propagated to ancestor terms by the benchmark's authors: seven of seven
  ancestor relations tested on training chains hold at 100% (`docs/data/label_pipeline.md`).
- **Chains with no label** are dropped from the score, never counted as all-negative.

## Measured reference points (same code, same validation chains)

| reference | cellular component | molecular function |
|---|---|---|
| random scores | 0.0321 | ~0.02 |
| every term at its training frequency | **0.2495** | ~0.15 |
| five-seed depth-map mean (validation) | **0.3358 +- 0.0058** | 0.3259 (single run) |
| published structure-only graph network (test) | 0.450 | 0.580 |

The frequency floor is recomputed inside every run from that run's own training labels, so a
subset run is judged against its own floor: 0.2408 on the 1,000-chain training subset, 0.2467 on
the validation set from that subset's frequencies, 0.1899 on the training sample used for
training Fmax.

## Diagnostics recorded next to the score

Every epoch also records the **between-protein prediction spread** - the mean, over outputs, of
the standard deviation of that output across validation proteins. A spread collapsing towards
zero means the network is emitting the base rates and ignoring its input; training loss alone
does not reveal this, and in the 3D diagnostics the loss fell smoothly throughout a plateau that
only the spread exposed.
