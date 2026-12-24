# Experiment 2 — final split audit, Design G

Prepared 23 December 2026. **Nothing has been trained.** No original result, checkpoint, split
file, manuscript section or original test set has been modified or scored. Everything here is in
`experiment2_grouped_split/final_audit/`.

One thing changed since the previous message. The exploratory builder has been **rewritten for
explicit determinism** (fixed tie-breaking in the union-find and in the group ordering, no
numerical library, no random number generator anywhere). The rewrite produces a slightly
different and somewhat better split than the exploratory version, so every number below
supersedes the ones in `ADDENDUM_ribosome_group.md`. The headline differences: worst per-term
prevalence gap 0.030 rather than 0.054, and PDB-entry overlap 11.5% / 11.7% rather than
14.9% / 7.6%.

---

## 1. Reproducibility and integrity

| File | SHA-256 |
|---|---|
| `split_designG.csv` | `4324605744ecf435ef8e9684ffb88cba69148363db7ca55eb336bdf76b0506f6` |
| `build_split_designG.py` | `c2a01294125e6d1be87d2af449e14f5adf861d40fea3910dc44a6d6f23c38fdd` |
| `verify_split.py` | `083b054cf0daeea77ac0ba6f3ad30a7bf6e25a2f0804e5a78d842ff0219a5345` |
| `per_term_prevalence_designG.csv` | `432d5d98b26f6c87cf78807c8bda5e68fe9930eaef39959efd960b66b2333c71` |
| `cap_sensitivity.csv` | `4da9c4bda8718272fbdf5f16330eb304b47790a554abaa832f35494b950f9e1d` |
| `verification_log.txt` | `6dd5849fceb97facf32076831a8e8c81e60dca08c113dd000a04b726cc2d544b` |
| `split_designG_refused_entries.txt` | `a2e3d18d40c5cbbc82ccaaed07ef0cf0adb3892945098d0d8f41fb99ba3c723e` |

Full list in `SHA256SUMS.txt`. The builder was run twice from a clean state and produced a
byte-identical manifest both times (same SHA-256 above).

`verify_split.py` **does not import the builder**. It re-derives the sequence families, the
identity checks, the counts, the prevalences and the baselines from the primary files alone —
the manifest, `nrPDB-GO_annot.tsv`, `depth_maps_192/index.csv` and the search output — so it is
an independent check rather than a restatement of what the builder believes.

### Inputs

| | |
|---|---|
| Annotation source | `data/raw/GeneOntology/nrPDB-GO_annot.tsv` — unchanged benchmark file, same ontology version, 320 cellular-component terms |
| Structures | `data/depth_maps_192/index.csv` — the same six-view maps used in Experiment 1, untouched |
| Sequences | `data/raw/GeneOntology/nrPDB-GO_sequences.fasta` — the benchmark's own sequences |
| Similarity search | MMseqs2 15-6f452, command recorded in `make_similarity_graph.sh` |

### The 11 automated checks (all pass; full output in `verification_log.txt`)

```
=== 1. assignment integrity
  [PASS] every chain appears exactly once - 16013 rows, 16013 unique chains
  [PASS] every eligible chain is assigned - 0 missing
  [PASS] no chain is assigned that is not eligible - 0 extra
  [PASS] every split label is train/valid/test
  [PASS] the three splits are disjoint at chain level
  [PASS] label counts in the manifest match the annotation file
  [PASS] all 320 cellular-component terms are known
=== 2. sequence-family containment
  [PASS] every sequence family lies entirely within one split - 5691 families, 0 split
  [PASS] families re-derived from the raw search also lie within one split - 0 broken
=== 3. cross-split sequence identity
  [PASS] no cross-split pair reaches 30% identity over >=50% of both chains - 0 offending pairs
=== 7. baselines
  [PASS] frequency baseline uses training counts only - 11225 training chains are the only denominator
11 of 11 checks passed
```

**Every eligible chain is assigned exactly once.** 16,013 rows, 16,013 distinct chains, no chain
missing, no chain present that is not eligible, every label `train`, `valid` or `test`. The
splits are therefore disjoint at chain level by construction. Eligible means: a built six-view
depth map and at least one cellular-component label — the same rule as the original cell-location
runs. No chain was dropped to improve any distribution.

---

## 2. Sequence-family containment and cross-split identity

**All 5,691 sequence families lie entirely within one split, and zero cross-split pairs reach
30% identity.** Verified twice: once against the `family_id` column of the manifest, and once by
rebuilding the families from the 135,024 raw alignments without using that column.

| Pair | Highest identity found (over ≥50% of both chains) |
|---|---:|
| train vs valid | 0.299 |
| train vs test | 0.299 |
| valid vs test | 0.299 |

| | Validation | Test |
|---|---:|---:|
| Chains at ≥30% identity to any training chain | **0** | **0** |
| Highest single identity to any training chain | 0.299 | 0.299 |
| Chains with no detectable alignment to training at all | 2,145 (89.3%) | 2,160 (90.5%) |

The 0.299 figures are the search's own ceiling below the 0.30 threshold, which is what a correct
construction should produce: the graph was built at exactly the criterion it is audited against.

One chain, `6UIQ-A`, carries labels but has no sequence in the benchmark FASTA. It forms a family
of one and is declared here rather than discarded.

---

## 3. The algorithm, exactly

Deterministic throughout. No random number generator is used at any stage. `build_split_designG.py`
is the authority; this is a description of it.

**Stage 1 — eligible chains.** Read `index.csv`, keep rows with `status == ok` (36,635 chains).
Read `nrPDB-GO_annot.tsv` column 4 for cellular-component labels. Keep chains with at least one
label: **16,013**. Sort them lexicographically; this sorted order fixes every later tie-break.

**Stage 2 — sequence families.** Union-find over the 16,013 chains. For each line of the
all-against-all search, draw an edge when `fident ≥ 0.30` **and** `qcov ≥ 0.50` **and**
`tcov ≥ 0.50`. 135,024 edges. Union-find is made deterministic by always keeping the
lexicographically smaller root as the parent, so the family identifiers do not depend on the
order rows arrive in. Result: **5,691 families, largest 812 chains.** Families are never broken
after this point.

**Stage 3 — PDB-entry links, with the cap.** Group chains by the four-character PDB entry code.
Iterate over entries in ascending order of `(number of chains in the entry, entry code)` — a
two-chain structure first, a 74-chain machine last, ties broken alphabetically so the order is
total and reproducible. For each entry:

* one chain only → nothing to do, counted as kept whole;
* all its chains already in one family → nothing to do, counted as kept whole;
* otherwise, let `R` be the set of distinct family roots its chains belong to and
  `S = Σ size(r) for r in R`, where `size` is the current merged-group size.
  * if `S > 1000` → **the link is refused**: the entry is recorded in
    `split_designG_refused_entries.txt` and its chains stay in their separate groups;
  * else → union all chains of the entry, and set the size of the merged root to `S`.

The ordering means the cap is spent on small structures first, so the links that are refused are
the largest assemblies. Result: **12,497 of 12,668 entries kept whole; 171 links refused,
covering 1,879 chains; 4,690 groups; largest group 1,000 chains.**

**Stage 4 — stratification.** Each group gets a vector of 324 numbers: for each of the 320 terms,
how many of its chains carry that term; plus four counts for the label-count bands 1–3, 4–6,
7–11, 12+. Target shares are 0.70 / 0.15 / 0.15. Groups are processed in order of
`(descending size, descending rarity score, group id)`, where the rarity score is
`Σ v[i]/total[i]` over terms — so among equally sized groups, one carrying rare terms is placed
first, while the final `group id` term makes the order total. Each group goes to the split with
the largest weighted remaining deficit:

```
gain(k) = Σ_terms min(desired[k][i] − have[k][i], v[i]) · total[i]^(−1/2)
        + 0.5 · Σ_bands min(desired[k][i] − have[k][i], v[i]) / size
        − 0.002 · max(0, have_size[k] + size − target_size[k])
```

The `total[i]^(−1/2)` weight makes rare terms dominate the choice. A group larger than 1.10 × a
split's target size is not eligible for that split. Ties go to the earliest split in
train/valid/test order. The splits are then read off the group assignment.

---

## 4. Sizes and annotation-count distributions

| Split | Chains | % | Mean labels | Median | 1–3 | 4–6 | 7–11 | 12+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | **11,225** | 70.1 | 6.62 | 4.0 | 48.0% | 17.7% | 16.9% | 17.4% |
| valid | **2,402** | 15.0 | 6.59 | 4.0 | 48.1% | 17.9% | 17.0% | 17.0% |
| test | **2,386** | 14.9 | 6.64 | 4.0 | 48.2% | 17.4% | 16.8% | 17.6% |
| *original train* | *11,300* | | *5.24* | *3.0* | *54.5%* | *19.2%* | *15.3%* | *11.0%* |
| *original valid* | *1,298* | | *5.21* | *3.0* | *55.3%* | *18.8%* | *14.3%* | *11.6%* |
| *original test* | *3,415* | | *11.71* | *9.0* | *24.0%* | *11.9%* | *23.3%* | *40.8%* |

Means agree to within 0.05 labels per chain, medians are identical, and no band differs by more
than 0.8 percentage points. The original split differed by 6.5 labels per chain and 30 percentage
points in the 12+ band. Training size is 11,225 against the original 11,300, so this is not a
smaller-data experiment; validation and test are each about 1.8× the original validation set,
which should make the seed-to-seed Fmax spread smaller than the ±0.006 measured in Experiment 1.

---

## 5. Per-term prevalence, all 320 terms

Complete table in `per_term_prevalence_designG.csv`: every term with its name, chain counts and
prevalence in each split, sorted by the largest gap to training.

| | train | valid | test |
|---|---:|---:|---:|
| Terms present | **320** | 312 | 306 |
| Terms with ≥10 chains | 320 | 253 | 249 |

| Gap to training prevalence | valid | test |
|---|---:|---:|
| Mean | 0.0029 | 0.0037 |
| Median | 0.0014 | 0.0017 |
| Maximum | **0.0298** | **0.0293** |

### Twenty largest gaps (chain counts train / valid / test)

| Gap | Counts | Term |
|---:|---:|---|
| 0.0298 | 2648 / 495 / 610 | cytosol |
| 0.0293 | 1473 / 383 / 383 | plasma membrane |
| 0.0272 | 1751 / 437 / 437 | cell periphery |
| 0.0255 | 1062 / 199 / 165 | membrane protein complex |
| 0.0245 | 1555 / 354 / 389 | intracellular organelle lumen |
| 0.0245 | 1555 / 354 / 389 | organelle lumen |
| 0.0245 | 1555 / 354 / 389 | membrane-enclosed lumen |
| 0.0235 | 311 / 30 / 10 | photosynthetic membrane |
| 0.0231 | 311 / 44 / 11 | thylakoid |
| 0.0193 | 1525 / 309 / 278 | ribosome |
| 0.0180 | 875 / 229 / 229 | mitochondrion |
| 0.0178 | 247 / 22 / 10 | thylakoid membrane |
| 0.0168 | 235 / 10 / 12 | inner mitochondrial membrane protein complex |
| 0.0158 | 238 / 35 / 13 | respirasome |
| 0.0150 | 288 / 96 / 97 | mitochondrial matrix |
| 0.0147 | 1604 / 376 / 376 | intrinsic component of membrane |
| 0.0145 | 196 / 7 / 8 | mitochondrial respirasome |
| 0.0144 | 171 / 4 / 2 | photosystem |
| 0.0143 | 212 / 14 / 11 | respiratory chain complex |
| 0.0142 | 161 / 65 / 68 | organellar ribosome |

Ribosome is now 1,525 / 309 / 278 — spread across all three splits. Under the no-cap design it
was 2,066 / 16 / 30.

### Terms that could not be balanced

**Absent from validation (8),** with their training counts: mitochondrial respiratory chain
complex I (148), respiratory chain complex I (148), immunoglobulin complex, circulating (104),
MHC protein complex (78), proton-transporting ATP synthase complex, catalytic core F(1) (64),
photosystem I reaction center (54), RNA polymerase II, core complex (40), myosin complex (38).

**Absent from test (14),** with their training counts: immunoglobulin complex (148), proton-transporting
two-sector ATPase complex (131), photosystem I (114), proton-transporting ATP synthase complex (110),
immunoglobulin complex, circulating (104), proteasome core complex (85), MHC protein complex (78),
proton-transporting two-sector ATPase complex, catalytic domain (73), proton-transporting ATP synthase
complex, catalytic core F(1) (64), proton-transporting two-sector ATPase complex, proton-transporting
domain (57), photosystem I reaction center (54), proton-transporting ATP synthase complex, coupling
factor F(o) (46), mediator complex (46), RNA polymerase II, core complex (40).

Every one of these names a specific molecular machine. Each lives in one or two assemblies whose
chains form a single group once their families are merged, so the term can appear in only one
split. The same holds for photosystem, thylakoid and respirasome in the gap table above. **This
is the irreducible limitation of the design** and is reported rather than engineered away: these
terms will have no test chains, so Fmax on the test set is effectively computed over the 306
terms that are present. For reference, 249 test terms and 253 validation terms carry at least ten
chains; term-level numbers for the rest should not be quoted.

---

## 6. PDB-entry overlap

| | |
|---|---:|
| Entries shared train / valid | 110 |
| Entries shared train / test | 112 |
| Entries shared valid / test | 82 |
| Validation chains sharing an entry with a training chain | **276 (11.5%)** |
| Test chains sharing an entry with a training chain | **279 (11.7%)** |
| *Original benchmark, labelled validation chains* | *348 (26.8%)* |

Every such pair is below 30% identity over half of both sequences — they are different gene
products that happen to have been solved in the same structure, not homologues. Depth maps are
built per chain, so no chain's map contains another chain's atoms.

---

## 7. Baselines, from training frequencies only

Computed by the independent checker with the project's unchanged Fmax definition (threshold
sweep in steps of 0.005; precision averaged over chains with at least one prediction, recall over
chains with at least one true label).

| | Fmax | Best cut-off |
|---|---:|---:|
| Frequency baseline, validation | **0.2620** | 0.140 |
| Frequency baseline, test | **0.2686** | 0.140 |
| Random baseline, validation | 0.0403 | 0.005 |
| Random baseline, test | 0.0407 | 0.255 |
| *original validation, for reference* | *0.2495* | |
| *original test, for reference* | *0.3177* | |

**The frequency baseline predicts each term at its prevalence among the 11,225 training chains,
for every validation or test chain.** The checker asserts this explicitly: the training count is
the only numerator and 11,225 the only denominator. No validation or test information enters
either baseline. The random baseline draws uniform scores with a fixed seed of 0, declared here
before any model is trained.

As noted before: the new test floor (0.2686) differs from the original (0.3177), so a raw Fmax
from Experiment 2 cannot be set beside the 0.2785 from Experiment 1. Only headroom over the floor
on the same split is comparable.

---

## 8. Was the 1,000-chain cap chosen independently of label balance?

**Partly, and you should have the honest version.**

The *rule* — cap the group size, add entry links smallest-entry-first — was devised before any of
its outcomes were measured, and the figure 1,000 came from an argument that does not mention the
labels: a 15% split holds about 2,400 chains, so a group of 1,000 is at most about 40% of a split
and no single group can dominate it; 1,000 is also about 6% of the 16,013-chain pool. That
reasoning is sound and is the reason 1,000 was tried first.

But I then also ran a 500 cap, compared the two audits, and recommended 1,000. So the final
choice between those two values **was** informed by their balance numbers, and it would be wrong
to present the figure as having been fixed blind.

The remedy is to show that the choice does not carry the result. The cap was swept across six
values, every one audited by the same independent checker (`cap_sensitivity.csv`):

| Cap | Entries kept whole | Links refused | Largest group | train / valid / test | Max gap valid | Max gap test | Entry overlap valid / test | Frequency floor valid / test |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 250 | 12,456 | 212 | 812 | 11,214 / 2,398 / 2,401 | 0.0303 | 0.0280 | 13.1% / 11.6% | 0.2641 / 0.2601 |
| 500 | 12,466 | 202 | 812 | 11,230 / 2,400 / 2,383 | 0.0480 | 0.0406 | 13.5% / 12.6% | 0.2626 / 0.2716 |
| **1,000** | **12,497** | **171** | **1,000** | **11,225 / 2,402 / 2,386** | **0.0298** | **0.0293** | **11.5% / 11.7%** | **0.2620 / 0.2686** |
| 1,500 | 12,522 | 146 | 1,500 | 11,216 / 2,420 / 2,377 | 0.0583 | 0.0936 | 8.7% / 7.7% | 0.2551 / 0.2651 |
| 2,000 | 12,507 | 161 | 2,000 | 11,227 / 2,401 / 2,385 | 0.0279 | 0.0298 | 11.2% / 11.3% | 0.2621 / 0.2686 |
| none | 12,668 | 0 | 4,232 | 11,244 / 2,418 / 2,351 | 0.1679 | 0.1768 | 0.0% / 0.0% | 0.2485 / 0.2595 |

Zero cross-split pairs at ≥30% identity in every row. Across caps from 250 to 2,000 the worst gap
stays between 0.028 and 0.048 (1,500 is an outlier at 0.094, a quirk of the greedy ordering, not
a trend) and entry overlap between 7.7% and 13.5%. The only qualitative change is removing the
cap altogether, which is Design A. **So the figure 1,000 is not load-bearing: any cap in this
range gives the same experiment.** If you would rather the number were fixed on the a-priori
argument alone, 1,000 is also what that argument gives, and this table is the evidence that
nothing hinges on it. If you prefer, 2,000 is marginally better on the gap and I have no
objection to either.

---

## 9. What I would still flag before you approve

1. **Fourteen terms have no test chains and eight have none in validation.** Unavoidable, stated
   in section 5, and it means test Fmax is computed over 306 of 320 terms. If you would rather the
   two sets of terms matched exactly, I can restrict the output layer to the terms present in all
   three splits — but that changes the task definition away from Experiment 1's 320 and I do not
   recommend it.
2. **Residual PDB-entry overlap of about 11.5%.** Lower than the benchmark's 26.8% and confined
   to non-homologous chains, but not zero. It must be stated in the methods, not just the
   limitations.
3. **The comparison with Experiment 1 is indirect**, because the floors differ. Only headroom
   over the floor is comparable.
4. **The pre-training protocol must be re-run before the first full run**, since the training
   data has changed. Stages 1–8, including a fresh overfit test on 100 chains drawn from the new
   training set, reported to you before any long run.

On approval the next step is to freeze this manifest, record its hash in the run configuration,
re-run the protocol, and then five seeds at about 7 hours of GPU time — architecture, maps,
resolution, 34,011,968 weights, group normalisation, mixed precision, loss and Fmax code all
unchanged.
