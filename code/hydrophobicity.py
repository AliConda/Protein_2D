"""
hydrophobicity.py  -  the Kyte-Doolittle table, and how it is put onto atoms.

WHAT THIS IS
  Kyte and Doolittle (1982) gave each of the 20 amino acids one number saying how
  much it prefers grease to water. Positive = water-hating (greasy), negative =
  water-loving. Isoleucine is the greasiest (+4.5), arginine the most water-loving
  (-4.5). Nothing else about the amino acid is used.

HOW IT LANDS ON AN ATOM
  The value belongs to the RESIDUE, not the atom. Every atom of one residue gets the
  same number, read from the three-letter residue name that is already on every ATOM
  line of the file (res_name). No sequence file, no extra download.

MODIFIED RESIDUES
  The reader in projection_protein.py keeps 20 modified amino acids that some files
  write as HETATM although they are part of the chain (MSE = selenomethionine and
  friends). Each of those is given the value of the ordinary amino acid it is a
  modified copy of - MSE gets methionine's +1.9, SEP (phosphoserine) gets serine's
  -0.8, and so on - because the modification changes a few atoms, not what kind of
  residue it is. The list is PARENT below.

ANYTHING ELSE
  A residue name that is in neither table (UNK, a ligand, a metal, a nucleotide) gets
  NO value: its atoms are left out of the hydrophobicity average, so a pixel holding
  only such atoms comes out empty in the hydrophobicity channel even though it is
  occupied in the distance channel. It is never given a made-up number such as 0,
  which would read as "mildly water-loving" and is a lie. In practice this is a
  handful of atoms per 100,000; the build reports the exact share.

SCALE
  Raw values run -4.5 to +4.5. Dividing by 4.5 puts them exactly in -1 to +1, which is
  the size of number the network already sees in the distance channel (that one is
  divided by 30 A). KD_SCALE below is that divisor.
"""

# Kyte-Doolittle hydropathy index, the standard 20 (Kyte & Doolittle 1982, J Mol Biol 157:105)
KD = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5, "CYS": 2.5,
    "GLN": -3.5, "GLU": -3.5, "GLY": -0.4, "HIS": -3.2, "ILE": 4.5,
    "LEU": 3.8, "LYS": -3.9, "MET": 1.9, "PHE": 2.8, "PRO": -1.6,
    "SER": -0.8, "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}

# The modified amino acids the reader keeps (projection_protein.MODIFIED_AA), each pointing at
# the ordinary amino acid it is a modified copy of.
PARENT = {
    "MSE": "MET",   # selenomethionine: sulphur swapped for selenium
    "FME": "MET",   # N-formylmethionine: the first residue of bacterial proteins
    "SEP": "SER",   # phosphoserine
    "TPO": "THR",   # phosphothreonine
    "PTR": "TYR",   # phosphotyrosine
    "CSO": "CYS",   # oxidised cysteine (S-hydroxy)
    "CSD": "CYS",   # oxidised cysteine (sulphinic)
    "OCS": "CYS",   # oxidised cysteine (sulphonic)
    "CME": "CYS",   # cysteine with a mercaptoethanol on it
    "CAS": "CYS",   # cysteine with a dimethylarsenic on it
    "CSX": "CYS",   # oxidised cysteine
    "SEC": "CYS",   # selenocysteine, the 21st amino acid: cysteine with selenium
    "MLY": "LYS",   # methylated lysine
    "M3L": "LYS",   # trimethylated lysine
    "ALY": "LYS",   # acetylated lysine
    "KCX": "LYS",   # carboxylated lysine
    "LLP": "LYS",   # lysine joined to vitamin B6
    "PYL": "LYS",   # pyrrolysine, the 22nd amino acid
    "HYP": "PRO",   # hydroxyproline, the one in collagen
    "PCA": "GLU",   # pyroglutamate: a glutamate whose end has closed into a ring
}

KD_SCALE = 4.5   # divide by this to get -1 to +1


def kd_table():
    """One lookup holding the 20 standard names and the 20 modified ones."""
    t = dict(KD)
    for mod, parent in PARENT.items():
        t[mod] = KD[parent]
    return t


KD_ALL = kd_table()


def atom_values(res_names):
    """res_names: the res_name column of the atom table (one entry per atom).

    Returns (values, known): values = the Kyte-Doolittle number of each atom's residue
    (0.0 where the residue name is unknown, but see `known`), known = True where the
    name was found. Atoms with known False are left out of the averages."""
    import numpy as np
    names = np.asarray(res_names, dtype=object)
    vals = np.zeros(len(names), dtype=np.float64)
    known = np.zeros(len(names), dtype=bool)
    for i, n in enumerate(names):
        v = KD_ALL.get(str(n).strip().upper())
        if v is not None:
            vals[i] = v
            known[i] = True
    return vals, known
