# How labels are read, and why the test set has more of them a chain

Written 23 December 2026, from the construction code and the training and validation rows only.
No test label was read. The full version, with the numbers, is section 2a of
`../records/experiment1_test_protocol.md`; this is the short record for
anyone looking in the data documentation.

1. **One file, one parse, no split branch.** `read_mf_labels()` reads `nrPDB-GO_annot.tsv` once
   and builds one chain-to-terms dictionary for every chain in it. Nothing in the code treats
   train, validation and test differently.
2. **Ontology version.** Fixed inside that file, together with the 320 cellular-component term
   ids on line 10. No live Gene Ontology release is ever queried, so no version skew is possible.
3. **Propagation.** We apply none; the file is already propagated. Verified on training chains
   alone, seven ancestor relations out of seven hold at 100% (for example all 186 training
   chains annotated *nucleolus* also carry *nuclear lumen* and *nucleus*).
4. **Filtering to the 320 terms.** `label_matrix()` ignores any term outside the list. On
   training and validation this removes nothing: 5.24 and 5.21 labels a labelled chain before
   and after.
5. **Missing and duplicate annotations.** An absent chain or an empty field gives an empty list
   and the chain is excluded by `labelled()`. A repeated term sets the same matrix cell twice.
6. **The density comparison was not like for like.** 2.04 labels a chain for validation counts
   all 3,323 listed chains, 61% of which carry no cellular-component label. Counted over
   labelled chains, as the test figure is, validation carries 5.21 and training 5.24.
7. **What remains is a property of the benchmark, not of our processing.** 100% of test chains
   carry a cellular-component label against 37.8% of training chains, so the test set is a
   curated, annotation-rich subset; a well-studied protein sits deeper in the ontology and
   therefore gains more ancestors under propagation. That is a hypothesis, offered as one, and
   the evaluation run recomputed the test density with the same function: 11.71
   (`records/cc_test_final/summary.json`).
