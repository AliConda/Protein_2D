"""research_paths.py - where the project's data and results live. Every script imports from here.

ROOT, the folder that holds data/ and results/, is resolved in this order:
  1. the PROTEIN_RESEARCH_ROOT environment variable, if it is set;
  2. the first directory at or above this file that contains a `data` folder. The repository
     ships with a `data/` folder, so a plain clone needs no configuration at all;
  3. the current working directory, if that contains a `data` folder;
  4. otherwise the repository root, where a script that needs the data stops on a clear
     "no such file" rather than writing somewhere unexpected.

ROOT must contain data/raw/GeneOntology/ (the benchmark archive, unpacked). It is where derived
inputs and new results are written.

  set PROTEIN_RESEARCH_ROOT=D:\\protein            (Windows)
  export PROTEIN_RESEARCH_ROOT=/scratch/protein    (Linux, macOS)

REPO is always the repository itself, wherever ROOT points. The frozen split, the recorded
results of the paper (records/) and its figures live there.
"""
import os
from pathlib import Path


def find_root() -> Path:
    env = os.environ.get("PROTEIN_RESEARCH_ROOT")
    if env:
        return Path(env).expanduser()
    here = Path(__file__).resolve()
    for d in [here.parent] + list(here.parents):
        if (d / "data").is_dir():
            return d
    if (Path.cwd() / "data").is_dir():
        return Path.cwd()
    return here.parent.parent


ROOT = find_root()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
GENE_ONTOLOGY = DATA / "raw" / "GeneOntology"

REPO = Path(__file__).resolve().parent.parent
RECORDS = REPO / "records"      # the logs and result tables behind the paper, never written to
FIGURES = REPO / "figures"
