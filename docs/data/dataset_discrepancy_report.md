# The eight missing structures and the two unlisted chains: what they are and what they affect

Investigated 2026-12-22, before any test-set evaluation. **No split was
modified.** Everything below was measured directly from the archive and the map index; the
commands are at the end so the check can be repeated.

## Finding 1: eight chains are listed in a split file with no structure in the archive

| split | chain | in the annotation file? | labels MF / BP / CC |
|---|---|---|---|
| train | 5O61-BH | yes | 4 / 5 / 3 |
| train | 5O61-I | yes | 5 / 9 / 6 |
| train | 5O61-K | yes | 2 / 5 / 3 |
| train | 5O61-R | yes | 4 / 21 / 3 |
| valid | 2MNT-A | **no** | - |
| valid | 3OHM-B | **no** | - |
| valid | 4UDF-1B | yes | 1 / 0 / 3 |
| test | 5JM5-A | yes | 12 / 163 / 8 |

The archive contains 29,898 / 3,322 / 3,415 structure files while the split lists name
29,902 / 3,323 / 3,416. The difference is exactly these eight. Two of them (2MNT-A, 3OHM-B)
are not in the annotation file either, so they carry no labels at all and could never have been
used. The four train chains are all from one PDB entry, 5O61, whose chains have two-letter
identifiers - the same family of identifiers that needed the column-shift fix in the reader -
which suggests they were dropped when the archive was packaged rather than by anything we did.

**Effect on this work: none.** The experiments iterate over the structure files that exist, not
over the lists, so these chains were never in any training, validation or test population. Our
counts (29,898 / 3,322 / 3,415) are the counts the GearNet paper reports, so the published
comparison is unaffected. 5JM5-A is also absent from our test population, which matters only when
the test set is scored: our test set will hold 3,415 chains and the archive's `<95%` column lists
3,416.

## Finding 2: two validation structures appear in no split list

`2N87-A` and `7SQ2-B` are in the archive's `valid/` folder but in none of the three lists. Both
are in the annotation file. Their labels:

| chain | MF | BP | CC |
|---|---|---|---|
| 2N87-A | 4 | 0 | **0** |
| 7SQ2-B | 6 | 6 | **0** |

**Effect on the cell-location work: none at all.** Neither carries a cellular-component label, and
the cell-location runs use labelled chains only, so both were excluded automatically. They were
part of the 3,322-chain validation set in the earlier molecular-function runs, where they
contributed 2 chains in 3,322 (0.06%).

## Finding 3, not asked for but more important: chains of the same PDB entry sit on both sides of the split

While checking split integrity I measured something the paper should state:

| | chains | sharing a PDB entry with a training chain |
|---|---|---|
| validation (all) | 3,322 | 469 (14.1%) |
| validation (cell-location labelled) | 1,298 | **348 (26.8%)** |
| test (all) | 3,415 | 516 (15.1%) |
| test (cell-location labelled) | 3,415 | 440 (12.9%) |

Of the 3,931 validation/training chain pairs that come from the same PDB entry and both carry
cell-location labels, 1,654 have an **identical** set of labels.

For the test set the same count over its 2,427 same-entry pairs gives 371 with an identical
label set (15.3%).

Within the archive's own sequence-identity subsets of the test set, measured 23 December 2026
before any test score was computed:

| subset | chains | share an entry with a training chain |
|---|---|---|
| <30% | 1,717 | 271 (15.8%) |
| <40% | 1,937 | 291 (15.0%) |
| <50% | 2,199 | 311 (14.1%) |
| <70% | 2,733 | 356 (13.0%) |
| <95% (all) | 3,415 | 440 (12.9%) |

No chain appears in two splits - the split is clean at chain level, which is what the benchmark
promises - but different chains of the same crystal structure do. At the 95% sequence-identity
cutoff this is expected and it is a property of the published benchmark, so every published
number on this split carries it equally. It still means our validation figure is optimistic in
absolute terms.

**The direction matters.** The overlap is twice as high on validation (26.8%) as on test
(12.9%). The validation figure is therefore the more flattered of the two, and a fall from
validation to test cannot be attributed to leakage: if anything the test number is the cleaner
estimate. This is recorded here, in writing, before the test set was read, so that it cannot be
offered as an explanation invented after seeing a disappointing number.

## Recommended corrections

1. **Do not change the splits.** The populations are correct as used, they match the published
   counts, and altering them would break comparability with every published number.
2. **State the counts as measured** throughout the paper: 29,898 / 3,322 / 3,415 chains with
   structures, of which 11,300 / 1,298 / 3,415 carry a cellular-component label.
3. **Add one sentence to the methods** recording the eight listed-but-absent chains and the two
   unlisted structures, with the note that neither affects the reported populations. A reader who
   re-downloads the archive will otherwise think the counts are wrong.
4. **Add the entry-level overlap to the limitations**, with both figures (validation 26.8%,
   test 12.9%), alongside the existing statement about the 95% identity cutoff. Scoring the
   archive's stricter subsets (30-70%) remains the proper answer; they cost nothing extra once
   the test set is scored and the evaluation protocol now reports all four.
5. **When the test set is scored**, report 3,415 chains and note that the archive's `<95%` list
   names 3,416, the difference being 5JM5-A.

## How to repeat the check

```python
# counts, listed against present
for s in ("train", "valid", "test"):
    listed = {x.strip() for x in open(f"data/raw/GeneOntology/nrPDB-GO_{s}.txt") if x.strip()}
    present = {r.chain for _, r in index.iterrows() if r.split == s and r.status == "ok"}
    print(s, len(listed), len(present), sorted(listed - present), sorted(present - listed))

# entry-level overlap
entry = lambda c: c.split("-")[0]
train_entries = {entry(c) for c in train_chains}
shared = [c for c in valid_chains if entry(c) in train_entries]
```

---

**Status: final, 23 December 2026, written before the test set was scored.** The result is in `tables/table8_test_result.csv`. Findings 1 and 2 are closed and need no further work.
Finding 3 is carried into the limitations section of the manuscript and into the test-set
protocol. No split file was altered.
