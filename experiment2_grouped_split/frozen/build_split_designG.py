#!/usr/bin/env python3
"""
Experiment 2 - build the grouped, label-stratified cell-location split (Design G).

Deterministic: no random number generator is used anywhere in this script.
Re-running it on the same inputs reproduces split_designG.csv byte for byte.

Inputs (read-only):
  nrPDB-GO_annot.tsv          benchmark annotation file (320 cellular-component terms)
  depth_maps_192/index.csv    which chains have a built six-view depth map
  all.m8                      all-against-all MMseqs2 search (see make_similarity_graph.sh)

Output:
  split_designG.csv           chain, split, n_cc_labels, pdb_entry, family_id, group_id
"""
import argparse, collections, csv, hashlib, os, sys

IDENTITY   = 0.30   # minimum fraction identity for a similarity edge
COVERAGE   = 0.50   # minimum coverage of BOTH chains for a similarity edge
GROUP_CAP  = 1000   # a group may not exceed this many chains
TARGET     = (("train", 0.70), ("valid", 0.15), ("test", 0.15))
BANDS      = ((1, 3), (4, 6), (7, 11), (12, 10**9))


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # deterministic: the lexicographically smaller root always wins
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra
        return True


def read_annotations(path):
    with open(path) as fh:
        lines = fh.read().split("\n")
    terms = lines[9].strip().split("\t")        # line 10: cellular-component term ids
    names = lines[11].strip().split("\t")       # line 12: their names
    assert len(terms) == len(names) == 320, (len(terms), len(names))
    labels = {}
    for line in lines[12:]:
        if not line.strip():
            continue
        f = line.split("\t")
        labels[f[0]] = tuple(t for t in f[3].split(",") if t)
    return terms, names, labels


def read_present(path):
    chains = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "ok":
                chains.append(row["chain"])
    return chains


def build_families(chains, m8_path):
    """Connected components of the >=30% identity / >=50% mutual coverage graph."""
    members = set(chains)
    uf = UnionFind(chains)
    edges = 0
    with open(m8_path) as fh:
        for line in fh:
            q, t, fident, qcov, tcov = line.rstrip("\n").split("\t")
            if q == t or q not in members or t not in members:
                continue
            if float(fident) >= IDENTITY and float(qcov) >= COVERAGE and float(tcov) >= COVERAGE:
                uf.union(q, t)
                edges += 1
    return uf, edges


def build_groups(chains, uf):
    """Add PDB-entry links, smallest entry first, refusing any link that would
    take a group past GROUP_CAP chains. Returns (groups, kept, refused)."""
    entries = collections.defaultdict(list)
    for c in chains:                       # chains is sorted, so each list is sorted
        entries[c.split("-")[0]].append(c)
    size = collections.Counter(uf.find(c) for c in chains)
    kept, refused, refused_chains = 0, [], 0
    # ORDER: ascending number of chains in the entry, ties broken by entry id.
    # Smallest entries are the strongest case for keeping a structure whole.
    for entry in sorted(entries, key=lambda e: (len(entries[e]), e)):
        chains_in_entry = entries[entry]
        if len(chains_in_entry) == 1:
            kept += 1
            continue
        roots = sorted({uf.find(c) for c in chains_in_entry})
        if len(roots) == 1:                       # already one group: nothing to decide
            kept += 1
            continue
        if sum(size[r] for r in roots) > GROUP_CAP:
            refused.append(entry)
            refused_chains += len(chains_in_entry)
            continue
        kept += 1
        for other in chains_in_entry[1:]:
            uf.union(chains_in_entry[0], other)
        new_root = uf.find(chains_in_entry[0])
        merged = sum(size[r] for r in roots)
        for r in roots:
            size[r] = 0
        size[new_root] = merged
    groups = collections.defaultdict(list)
    for c in chains:
        groups[uf.find(c)].append(c)
    return groups, kept, refused, refused_chains


def stratify(groups, labels, terms):
    """Greedy iterative stratification over 320 term counts + 4 label-count bands.
    Deterministic: groups are processed in a fixed order and ties go to the
    earliest split in TARGET order."""
    term_index = {t: i for i, t in enumerate(terms)}
    n_terms, n_bands = len(terms), len(BANDS)

    def band_of(n):
        for i, (lo, hi) in enumerate(BANDS):
            if lo <= n <= hi:
                return i

    keys = sorted(groups, key=lambda r: (-len(groups[r]), r))
    vectors, sizes = [], []
    for r in keys:
        v = [0.0] * (n_terms + n_bands)
        for c in groups[r]:
            for t in labels[c]:
                v[term_index[t]] += 1
            v[n_terms + band_of(len(labels[c]))] += 1
        vectors.append(v)
        sizes.append(len(groups[r]))

    total = [sum(v[i] for v in vectors) for i in range(n_terms + n_bands)]
    n_chains = sum(sizes)
    weight = [1.0 / (total[i] ** 0.5) if i < n_terms and total[i] > 0 else 0.0
              for i in range(n_terms + n_bands)]
    desired = [[frac * total[i] for i in range(n_terms + n_bands)] for _, frac in TARGET]
    target_size = [frac * n_chains for _, frac in TARGET]
    have = [[0.0] * (n_terms + n_bands) for _ in TARGET]
    have_size = [0.0] * len(TARGET)

    # rarest-term-first within equal size: a group carrying a rare term is placed early
    rare = [sum(v[i] / total[i] for i in range(n_terms) if total[i] > 0) for v in vectors]
    order = sorted(range(len(keys)), key=lambda j: (-sizes[j], -rare[j], keys[j]))

    assignment = {}
    for j in order:
        v, s = vectors[j], sizes[j]
        best_k, best_gain = None, None
        for k in range(len(TARGET)):
            if s > target_size[k] * 1.10:          # too big for this split
                continue
            gain = 0.0
            for i in range(n_terms):
                if v[i]:
                    gain += min(desired[k][i] - have[k][i], v[i]) * weight[i]
            for i in range(n_terms, n_terms + n_bands):
                if v[i]:
                    gain += 0.5 * min(desired[k][i] - have[k][i], v[i]) / s
            gain -= 0.002 * max(0.0, have_size[k] + s - target_size[k])
            if best_gain is None or gain > best_gain:
                best_k, best_gain = k, gain
        if best_k is None:
            best_k = 0
        for i in range(n_terms + n_bands):
            have[best_k][i] += v[i]
        have_size[best_k] += s
        assignment[keys[j]] = TARGET[best_k][0]
    return assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--m8", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    terms, names, labels = read_annotations(a.annot)
    present = read_present(a.index)
    chains = sorted(c for c in present if len(labels.get(c, ())) > 0)
    print(f"chains with a depth map: {len(present)}")
    print(f"eligible (>=1 cellular-component label): {len(chains)}")

    uf, edges = build_families(chains, a.m8)
    families = collections.Counter(uf.find(c) for c in chains)
    print(f"similarity edges at >={IDENTITY:.0%} identity / >={COVERAGE:.0%} coverage: {edges}")
    print(f"sequence families: {len(families)}; largest {max(families.values())}")
    family_of = {c: uf.find(c) for c in chains}

    groups, kept, refused, refused_chains = build_groups(chains, uf)
    print(f"PDB entries kept whole: {kept}; entry links refused: {len(refused)} "
          f"({refused_chains} chains); groups: {len(groups)}; "
          f"largest {max(len(v) for v in groups.values())}")

    assignment = stratify(groups, labels, terms)

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["chain", "split", "n_cc_labels", "pdb_entry", "family_id", "group_id"])
        for c in chains:
            w.writerow([c, assignment[uf.find(c)], len(labels[c]), c.split("-")[0],
                        family_of[c], uf.find(c)])
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    print(f"written {a.out}\nSHA-256 {h}")
    with open(os.path.splitext(a.out)[0] + "_refused_entries.txt", "w") as fh:
        fh.write("\n".join(sorted(refused)) + "\n")


if __name__ == "__main__":
    main()
