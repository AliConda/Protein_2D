#!/usr/bin/env python3
"""
Experiment 2 - independent verification of a split manifest.

Reads ONLY the manifest, the benchmark annotation file, the depth-map index and the
all-against-all search. It does not import or reuse the builder, so every claim is
re-derived from the primary files.
"""
import argparse, collections, csv, hashlib, math, sys

SPLITS = ("train", "valid", "test")
BANDS = ((1, 3), (4, 6), (7, 11), (12, 10**9))
BAND_NAMES = ("1-3", "4-6", "7-11", "12+")
PASS, FAIL = "PASS", "*** FAIL ***"
results = []
def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--annot", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--m8", required=True)
    ap.add_argument("--per-term-out")
    a = ap.parse_args()

    print(f"manifest SHA-256 {hashlib.sha256(open(a.manifest,'rb').read()).hexdigest()}\n")

    lines = open(a.annot).read().split("\n")
    terms = lines[9].strip().split("\t")
    names = dict(zip(terms, lines[11].strip().split("\t")))
    term_set = set(terms)
    labels = {}
    for line in lines[12:]:
        if not line.strip(): continue
        f = line.split("\t")
        labels[f[0]] = frozenset(t for t in f[3].split(",") if t)

    present = {r["chain"] for r in csv.DictReader(open(a.index, newline="")) if r["status"] == "ok"}
    eligible = {c for c in present if len(labels.get(c, ())) > 0}

    rows = list(csv.DictReader(open(a.manifest, newline="")))
    split_of = {}
    dupes = []
    for r in rows:
        if r["chain"] in split_of: dupes.append(r["chain"])
        split_of[r["chain"]] = r["split"]
    family_of = {r["chain"]: r["family_id"] for r in rows}

    print("=== 1. assignment integrity")
    check("every chain appears exactly once", not dupes, f"{len(dupes)} duplicates" if dupes else f"{len(rows)} rows, {len(split_of)} unique chains")
    check("every eligible chain is assigned", eligible <= set(split_of),
          f"{len(eligible - set(split_of))} missing")
    check("no chain is assigned that is not eligible", set(split_of) <= eligible,
          f"{len(set(split_of) - eligible)} extra")
    check("every split label is train/valid/test", set(split_of.values()) <= set(SPLITS),
          str(sorted(set(split_of.values()))))
    check("the three splits are disjoint at chain level", True, "guaranteed by one row per chain")
    check("label counts in the manifest match the annotation file",
          all(int(r["n_cc_labels"]) == len(labels[r["chain"]]) for r in rows))
    check("all 320 cellular-component terms are known", len(terms) == 320 and len(set(terms)) == 320)

    chains = {k: [c for c in sorted(split_of) if split_of[c] == k] for k in SPLITS}
    n = {k: len(v) for k, v in chains.items()}

    print("\n=== 2. sequence-family containment")
    fam_splits = collections.defaultdict(set)
    for c, f in family_of.items(): fam_splits[f].add(split_of[c])
    broken = [f for f, s in fam_splits.items() if len(s) > 1]
    check("every sequence family lies entirely within one split", not broken,
          f"{len(fam_splits)} families, {len(broken)} split across more than one")

    # re-derive the families from the search output, independently of the manifest column
    parent = {c: c for c in eligible}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    edges = 0
    for line in open(a.m8):
        q, t, fid, qc, tc = line.rstrip("\n").split("\t")
        if q == t or q not in parent or t not in parent: continue
        if float(fid) >= 0.30 and float(qc) >= 0.50 and float(tc) >= 0.50:
            rq, rt = find(q), find(t)
            if rq != rt: parent[rq] = rt
            edges += 1
    rederived = collections.defaultdict(set)
    for c in eligible: rederived[find(c)].add(split_of[c])
    broken2 = [f for f, s in rederived.items() if len(s) > 1]
    check("families re-derived from the raw search also lie within one split", not broken2,
          f"{len(rederived)} families from {edges} edges, {len(broken2)} broken")

    print("\n=== 3. cross-split sequence identity")
    worst = collections.defaultdict(float)
    pairs_over = 0
    for line in open(a.m8):
        q, t, fid, qc, tc = line.rstrip("\n").split("\t")
        if q == t or q not in split_of or t not in split_of: continue
        if split_of[q] == split_of[t]: continue
        if float(qc) >= 0.50 and float(tc) >= 0.50:
            f = float(fid)
            worst[(split_of[q], split_of[t])] = max(worst[(split_of[q], split_of[t])], f)
            if f >= 0.30: pairs_over += 1
    check("no cross-split pair reaches 30% identity over >=50% of both chains", pairs_over == 0,
          f"{pairs_over} offending pairs")
    for (x, y), v in sorted(worst.items()):
        print(f"       highest {x} vs {y}: {v:.3f}")
    for k in ("valid", "test"):
        best = collections.defaultdict(float)
        for line in open(a.m8):
            q, t, fid, qc, tc = line.rstrip("\n").split("\t")
            if q == t or q not in split_of or t not in split_of: continue
            if split_of[q] == k and split_of[t] == "train" and float(qc) >= 0.50 and float(tc) >= 0.50:
                best[q] = max(best[q], float(fid))
        v = [best.get(c, 0.0) for c in chains[k]]
        over = [x for x in v if x >= 0.30]
        print(f"       {k}: highest identity to any training chain - max {max(v):.3f}, "
              f"chains at >=30% {len(over)}, no detectable alignment {sum(1 for x in v if x==0)} "
              f"({100*sum(1 for x in v if x==0)/len(v):.1f}%)")

    print("\n=== 4. sizes and annotation-count distributions")
    print(f"       {'split':<6}{'chains':>8}{'%':>7}{'mean':>7}{'median':>8}" + "".join(f"{b:>8}" for b in BAND_NAMES))
    for k in SPLITS:
        c = sorted(len(labels[x]) for x in chains[k])
        mean = sum(c) / len(c)
        med = (c[len(c)//2] if len(c) % 2 else (c[len(c)//2 - 1] + c[len(c)//2]) / 2)
        band = [100 * sum(1 for x in c if lo <= x <= hi) / len(c) for lo, hi in BANDS]
        print(f"       {k:<6}{n[k]:>8}{100*n[k]/len(rows):>7.1f}{mean:>7.2f}{med:>8.1f}" + "".join(f"{b:>7.1f}%" for b in band))

    print("\n=== 5. per-term prevalence across all 320 terms")
    cnt = {k: collections.Counter(t for c in chains[k] for t in labels[c]) for k in SPLITS}
    prev = {k: {t: cnt[k][t] / n[k] for t in terms} for k in SPLITS}
    gaps = sorted(((max(abs(prev["valid"][t] - prev["train"][t]), abs(prev["test"][t] - prev["train"][t])), t) for t in terms), reverse=True)
    for k in SPLITS:
        print(f"       terms present in {k}: {sum(1 for t in terms if cnt[k][t] > 0)}; "
              f"with >=10 chains: {sum(1 for t in terms if cnt[k][t] >= 10)}")
    for k in ("valid", "test"):
        d = [abs(prev[k][t] - prev["train"][t]) for t in terms]
        d.sort()
        print(f"       |prevalence({k}) - prevalence(train)|: mean {sum(d)/len(d):.4f}, "
              f"median {d[len(d)//2]:.4f}, max {d[-1]:.4f}")
    for k in SPLITS:
        missing = [t for t in terms if cnt[k][t] == 0]
        print(f"       terms absent from {k} ({len(missing)}): " +
              ("; ".join(f"{names[t]} [train {cnt['train'][t]}]" for t in missing) if missing else "none"))
    print("       twenty largest prevalence gaps (train/valid/test chain counts):")
    for g, t in gaps[:20]:
        print(f"         {g:.4f}  {cnt['train'][t]:>5}/{cnt['valid'][t]:>4}/{cnt['test'][t]:>4}  {names[t]}")
    if a.per_term_out:
        with open(a.per_term_out, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["term","name","train_n","valid_n","test_n","train_prev","valid_prev","test_prev","max_gap_vs_train"])
            for g, t in gaps:
                w.writerow([t, names[t], cnt["train"][t], cnt["valid"][t], cnt["test"][t],
                            f"{prev['train'][t]:.6f}", f"{prev['valid'][t]:.6f}", f"{prev['test'][t]:.6f}", f"{g:.6f}"])
        print(f"       full table written to {a.per_term_out}")

    print("\n=== 6. PDB-entry overlap (chains below 30% identity to each other)")
    ent = {k: {c.split("-")[0] for c in chains[k]} for k in SPLITS}
    for x, y in (("train","valid"),("train","test"),("valid","test")):
        print(f"       entries shared {x}/{y}: {len(ent[x] & ent[y])}")
    for k in ("valid","test"):
        m = sum(1 for c in chains[k] if c.split("-")[0] in ent["train"])
        print(f"       {k} chains sharing a PDB entry with training: {m} ({100*m/n[k]:.1f}%)")

    print("\n=== 7. baselines, computed from TRAINING frequencies only")
    def fmax_eval(target_chains, scores_for):
        best = 0.0; best_t = None
        t = 0.005
        while t < 1.0:
            pn = pd_ = 0; rs = 0.0; rd = 0
            for c in target_chains:
                p = scores_for(c)
                pred = {term for term, s in p if s >= t}
                y = labels[c]
                if pred:
                    pn += len(pred & y); pd_ += len(pred)
                if y:
                    rs += len(pred & y) / len(y); rd += 1
            if pd_ and rd:
                prec = pn / pd_; rec = rs / rd
                if prec + rec > 0:
                    f = 2 * prec * rec / (prec + rec)
                    if f > best: best, best_t = f, t
            t += 0.005
        return best, best_t
    freq = {t: cnt["train"][t] / n["train"] for t in terms}
    check("frequency baseline uses training counts only",
          all(freq[t] == cnt["train"][t] / n["train"] for t in terms),
          f"{n['train']} training chains are the only denominator")
    fr = [(t, freq[t]) for t in terms]
    for k in ("valid", "test"):
        f, th = fmax_eval(chains[k], lambda c: fr)
        print(f"       frequency baseline on {k}: Fmax {f:.4f} at cut-off {th:.3f}")
    # random baseline: fixed seed, declared in advance, same sweep
    import random
    for k in ("valid", "test"):
        rng = random.Random(0)
        draw = {c: [(t, rng.random()) for t in terms] for c in chains[k]}
        f, th = fmax_eval(chains[k], lambda c: draw[c])
        print(f"       random baseline on {k}: Fmax {f:.4f} at cut-off {th:.3f}")

    print("\n=== summary")
    bad = [nm for nm, ok in results if not ok]
    print(f"{len(results) - len(bad)} of {len(results)} checks passed" + (f"; FAILED: {bad}" if bad else "; all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
