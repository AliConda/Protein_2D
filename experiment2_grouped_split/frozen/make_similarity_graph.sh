#!/bin/sh
# Experiment 2 - step 1: all-against-all sequence search over the CC-labelled chains.
# MMseqs2 15-6f452 (static linux-avx2 build from the official GitHub release).
# Inputs : labelled.fasta  (benchmark nrPDB-GO_sequences.fasta restricted to the 16,012
#                           chains that have a 192 A depth map and at least one CC label)
# Output : all.m8          (query, target, fraction identity, query coverage, target coverage)
mmseqs easy-search labelled.fasta labelled.fasta all.m8 tmp \
  -s 7.5 --min-seq-id 0.25 -c 0.5 --cov-mode 0 -e 1e-3 --max-seqs 2000 \
  --format-output "query,target,fident,qcov,tcov"
