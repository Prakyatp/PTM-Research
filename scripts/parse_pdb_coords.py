#!/usr/bin/env python3
"""Verify PDB sequences against our FASTA, then write each surviving protein's CA coords.

Procedure for one PDB, exactly as agreed:

  1. Parse SEQRES records -- the authoritative sequence declared in the PDB header.
  2. Translate three-letter codes (MET, LYS, ...) to one-letter (M, K, ...).
  3. Cross-verify residue-by-residue against the FASTA we gave ESM-2. The length
     must match and every residue must agree. ANY disagreement drops the whole
     protein -- otherwise a later truncation would place sites at wrong coords.
  4. Only after the sequence check passes do we read the ATOM block and pull the
     CA atom of each residue. One CA = one row of (position, residue, x, y, z,
     pLDDT).
  5. Independently assert that the ATOM-block residue sequence also matches the
     FASTA, as a belt-and-braces check against odd PDB files.

Output: one big gzipped CSV with every residue's CA across every surviving
protein. The UniProt column joins to our High labels on Position == Position_Old.
"""
import argparse
import csv
import glob
import gzip
import os
import sys


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # a few non-standard residues AlphaFold occasionally emits
    "SEC": "U", "PYL": "O",
}


def load_fasta(path):
    seqs, current, buf = {}, None, []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    seqs[current] = "".join(buf)
                parts = line[1:].split("|")
                current = parts[1] if len(parts) >= 2 and parts[0] in ("sp", "tr") \
                    else line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if current is not None:
            seqs[current] = "".join(buf)
    return seqs


def parse_seqres(path):
    """PDB -> list of three-letter residues from the SEQRES block, in chain order."""
    three = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("SEQRES"):
                continue
            # SEQRES lines look like:
            #   SEQRES   1 A  427  MET ALA GLU GLN ASP VAL GLU ASN ASP LEU LEU ASP TYR
            # three-letter codes start at column 19
            three.extend(line[19:].split())
    return three


def parse_ca_atoms(path):
    """PDB -> list of (position, three-letter, x, y, z, pLDDT) for each CA."""
    rows = []
    in_model = True
    with open(path) as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                in_model = False
            if not (in_model and line.startswith("ATOM")):
                continue
            # PDB is fixed-width (columns 1-based 13-16 for atom name, etc.)
            if line[12:16].strip() != "CA":
                continue
            alt = line[16].strip()
            if alt and alt != "A":
                continue        # skip alternate conformations
            resname = line[17:20].strip()
            resnum = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            plddt = float(line[60:66])
            rows.append((resnum, resname, x, y, z, plddt))
    return rows


def verify(seqres_three, atoms, fasta_seq):
    """Check PDB SEQRES and ATOM against the FASTA. Return (ok, reason).

    Any disagreement drops the protein. The first mismatch is reported.
    """
    if len(seqres_three) != len(fasta_seq):
        return False, f"seqres_len {len(seqres_three)} vs fasta_len {len(fasta_seq)}"

    for i, three in enumerate(seqres_three):
        one = THREE_TO_ONE.get(three)
        if one is None:
            return False, f"unknown_residue@{i+1}:{three}"
        if one != fasta_seq[i]:
            return False, f"seqres@{i+1}:{three}->{one} vs fasta:{fasta_seq[i]}"

    if len(atoms) != len(fasta_seq):
        return False, f"ca_count {len(atoms)} vs fasta_len {len(fasta_seq)}"

    for i, (resnum, three, *_rest) in enumerate(atoms, 1):
        if resnum != i:
            return False, f"atom_numbering@{i}:{resnum}"
        one = THREE_TO_ONE.get(three)
        if one is None or one != fasta_seq[i - 1]:
            return False, f"atom@{i}:{three} vs fasta:{fasta_seq[i-1]}"

    return True, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="structure/pdb_cache")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out", default="structure/alphafold_coords.csv.gz")
    ap.add_argument("--report", default="structure/parse_report.csv")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"loading {args.fasta} ...", flush=True)
    fasta = load_fasta(args.fasta)
    print(f"  {len(fasta):,} proteins in FASTA\n")

    pdbs = sorted(glob.glob(f"{args.cache}/*.pdb"))
    print(f"{len(pdbs):,} PDBs in {args.cache}/")

    kept_rows = []
    report = []
    kept = 0
    dropped = {"no_fasta": 0, "parse_error": 0, "seq_mismatch": 0}
    plddt_sum = plddt_n = 0

    for i, path in enumerate(pdbs, 1):
        acc = os.path.basename(path)[:-4]
        if acc not in fasta:
            dropped["no_fasta"] += 1
            report.append((acc, "no_fasta", 0, 0, ""))
            continue

        fasta_seq = fasta[acc]
        try:
            seqres = parse_seqres(path)
            atoms = parse_ca_atoms(path)
        except Exception as e:
            dropped["parse_error"] += 1
            report.append((acc, "parse_error", 0, len(fasta_seq), str(e)[:120]))
            continue

        if not seqres or not atoms:
            dropped["parse_error"] += 1
            report.append((acc, "parse_error", len(seqres), len(fasta_seq),
                           "empty seqres or atoms"))
            continue

        ok, reason = verify(seqres, atoms, fasta_seq)
        if not ok:
            dropped["seq_mismatch"] += 1
            report.append((acc, "seq_mismatch", len(seqres), len(fasta_seq), reason))
            continue

        # verification passed -- record every residue's CA
        for resnum, three, x, y, z, plddt in atoms:
            kept_rows.append((acc, resnum, three, round(x, 3), round(y, 3),
                              round(z, 3), round(plddt, 2)))
            plddt_sum += plddt
            plddt_n += 1
        kept += 1
        report.append((acc, "ok", len(seqres), len(fasta_seq), ""))

        if i % 500 == 0 or i == len(pdbs):
            print(f"  {i:5,}/{len(pdbs):,}  kept {kept:,}  "
                  f"seq_mismatch {dropped['seq_mismatch']:,}  "
                  f"parse {dropped['parse_error']:,}  "
                  f"no_fasta {dropped['no_fasta']:,}", flush=True)

    print(f"\nwriting {args.out} ...", flush=True)
    with gzip.open(args.out, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["UniProt", "Position", "residue_3", "x", "y", "z", "pLDDT"])
        w.writerows(kept_rows)

    with open(args.report, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["UniProt", "status", "pdb_len", "fasta_len", "detail"])
        w.writerows(report)

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"\n{'='*64}")
    print(f"PDBs attempted         : {len(pdbs):,}")
    print(f"KEPT                   : {kept:,}  ({kept/max(len(pdbs),1):.1%})")
    print(f"  seq mismatch         : {dropped['seq_mismatch']:,}")
    print(f"  parse error          : {dropped['parse_error']:,}")
    print(f"  no FASTA entry       : {dropped['no_fasta']:,}")
    print(f"residues kept          : {len(kept_rows):,}")
    print(f"mean pLDDT across kept : {plddt_sum/max(plddt_n,1):.1f}")
    print(f"output                 : {args.out}  ({size_mb:.1f} MB)")
    print(f"per-protein report     : {args.report}")


if __name__ == "__main__":
    main()
