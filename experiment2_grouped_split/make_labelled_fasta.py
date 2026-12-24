#!/usr/bin/env python3
"""Write labelled.fasta, the input of frozen/make_similarity_graph.sh.

Keeps the benchmark's own sequences for the chains that have a depth map and at least one
cellular-component label. One such chain, 6UIQ-A, has no sequence in the benchmark file, so
16,013 eligible chains give 16,012 sequences; the split builder places it in a family of its own.
"""
import argparse
import csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True, help="nrPDB-GO_sequences.fasta")
    ap.add_argument("--annot", required=True, help="nrPDB-GO_annot.tsv")
    ap.add_argument("--index", required=True, help="depth_maps_192/index.csv")
    ap.add_argument("--out", default="labelled.fasta")
    a = ap.parse_args()

    with open(a.annot) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh.readlines()[12:]]
    labelled = {r[0] for r in rows if len(r) > 3 and r[3].strip()}
    with open(a.index, newline="") as fh:
        mapped = {r["chain"] for r in csv.DictReader(fh) if r["status"] == "ok"}
    keep = labelled & mapped

    sequences, name = {}, None
    with open(a.fasta) as fh:
        for line in fh:
            if line.startswith(">"):
                name = line[1:].split()[0]
                sequences[name] = []
            elif name:
                sequences[name].append(line.strip())
    found = sorted(keep & sequences.keys())
    with open(a.out, "w", newline="\n") as fh:
        for c in found:
            fh.write(f">{c}\n{''.join(sequences[c])}\n")
    print(f"{len(keep)} eligible chains, {len(found)} written to {a.out}; "
          f"without a sequence: {sorted(keep - sequences.keys())}")


if __name__ == "__main__":
    main()
