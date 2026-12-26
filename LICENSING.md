# Licensing

Two licences, chosen by the author: **MIT for the code, CC BY 4.0 for the paper**. CC BY 4.0 is
the licence PLOS ONE publishes under, so the figures and tables in this repository, which are the
paper's own, go with the paper rather than with the code. CC BY is not a software licence, which
is why the two are separate.

Those two are what has been decided. **For the written documentation and the experimental records
here, and for the data and model weights to be deposited, no licence has been stated yet**, and
none is proposed here. The benchmark material keeps its own terms whatever is decided.

| material | terms |
|---|---|
| the research code: `code/`, `experiment2_grouped_split/*.py` and the workflow | **MIT**, full text in [`LICENSE`](LICENSE), `Copyright (c) 2026 Ali Salimian` |
| the paper's figures and tables, as published with it: `figures/`, `tables/` | **CC BY 4.0**, with the paper |
| the written documentation and the experimental records: `docs/`, `records/`, and the Markdown files at the top of the repository | **no licence stated yet** |
| the data and model weights to be deposited alongside the paper, which are not in this repository | **no licence stated yet**; to be settled before the deposit is made |
| the benchmark structures, split and labels | **third party, and not covered by either licence above.** `GeneOntology.zip`, [doi:10.5281/zenodo.6622158](https://doi.org/10.5281/zenodo.6622158), CC BY 4.0, packaged from the split and labels of DeepFRI and distributed with GearNet. It is not included here; `REPRODUCE.md` says how to download it |
| the files here that list benchmark chain identifiers, term names or label counts | derived from that benchmark, so its terms and its attribution apply to them too: `experiment2_grouped_split/frozen/`, the per-term tables, and the chain lists inside `records/` |

## Still to do at public release

1. State the terms for the documentation, the experimental records, and the data and weights to
   be deposited. The Zenodo metadata carries `NOT-YET-STATED` until then.
2. Make the repository public.
3. Enable it in Zenodo **before** tagging `v1.0.0`: Zenodo archives only releases made after it is
   enabled, and a DOI, once minted, cannot be withdrawn.
4. Add the DOI, the version and the release date to `CITATION.cff` and to `README.md`.
