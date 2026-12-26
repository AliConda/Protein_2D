# Licensing

Two licences, chosen by the author: **MIT for the code, CC BY 4.0 for the paper**. CC BY 4.0 is
the licence PLOS ONE publishes under, so the figures and tables in this repository, which are the
paper's own, go with the paper rather than with the code. CC BY is not a software licence, which
is why the two are separate.

| material | terms |
|---|---|
| the research code: `code/`, `experiment2_grouped_split/*.py` and the workflow | **MIT**, full text in [`LICENSE`](LICENSE), `Copyright (c) 2026 Ali Salimian` |
| the paper's figures and tables, as published with it: `figures/`, `tables/` | **CC BY 4.0**, with the paper |
| the written documentation and the experimental records: `docs/`, `records/`, and the Markdown files at the top of the repository | **CC BY 4.0** |
| the data and model weights deposited alongside the paper, which are not in this repository | **CC BY 4.0** |
| the benchmark structures, split and labels | **third party, and not covered by either licence above.** `GeneOntology.zip`, [doi:10.5281/zenodo.6622158](https://doi.org/10.5281/zenodo.6622158), CC BY 4.0, packaged from the split and labels of DeepFRI and distributed with GearNet. It is not included here; `REPRODUCE.md` says how to download it |
| the files here that list benchmark chain identifiers, term names or label counts | derived from that benchmark, so its terms and its attribution apply to them too: `experiment2_grouped_split/frozen/`, the per-term tables, and the chain lists inside `records/` |

## Still to do at public release

1. Make the repository public.
2. Enable it in Zenodo **before** tagging `v1.0.0`: Zenodo archives only releases made after it is
   enabled, and a DOI, once minted, cannot be withdrawn.
3. Add the DOI, the version and the release date to `CITATION.cff` and to `README.md`.
