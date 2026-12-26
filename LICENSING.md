# Licensing

Two licences, chosen by the author: **MIT for the code, CC BY 4.0 for the paper**. CC BY 4.0 is
the licence PLOS ONE publishes under, so the figures and tables in this repository, which are the
paper's own, go with the paper rather than with the code. CC BY is not a software licence, which
is why the two are separate.

The written documentation and the experimental records are **CC BY 4.0** as well, settled on
26 December 2026 by the Zenodo deposit, which is published under that licence with the code under
MIT: [doi:10.5281/zenodo.25660503](https://doi.org/10.5281/zenodo.25660503). No model weights were
deposited and none have stated terms. The benchmark material keeps its own terms throughout.

| material | terms |
|---|---|
| the research code: `code/`, `experiment2_grouped_split/*.py` and the workflow | **MIT**, full text in [`LICENSE`](LICENSE), `Copyright (c) 2026 Ali Salimian` |
| the paper's figures and tables, as published with it: `figures/`, `tables/` | **CC BY 4.0**, with the paper |
| the written documentation and the experimental records: `docs/`, `records/`, and the Markdown files at the top of the repository | **CC BY 4.0**, as deposited on Zenodo on 26 December 2026 |
| the per-protein predictions of the two held-out evaluations, which are in the Zenodo record and not here | **CC BY 4.0**, in that record |
| the trained model weights | not deposited and not published; no terms stated |
| the benchmark structures, split and labels | **third party, and not covered by either licence above.** `GeneOntology.zip`, [doi:10.5281/zenodo.6622158](https://doi.org/10.5281/zenodo.6622158), CC BY 4.0, packaged from the split and labels of DeepFRI and distributed with GearNet. It is not included here; `REPRODUCE.md` says how to download it |
| the files here that list benchmark chain identifiers, term names or label counts | derived from that benchmark, so its terms and its attribution apply to them too: `experiment2_grouped_split/frozen/`, the per-term tables, and the chain lists inside `records/` |

## Where this stands

The licensing is settled and the archive is published. The DOI and the publication date are in
[`CITATION.cff`](CITATION.cff) and in the README.

What remains is the author's to do: make this repository public. The Zenodo record was deposited
by hand rather than through the GitHub integration, so a later snapshot means uploading a new
version to the same concept DOI, not tagging a release here.
