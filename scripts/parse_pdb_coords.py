#!/usr/bin/env python3
"""Turn cached AlphaFold PDBs into one big CSV of per-residue CA coordinates.

What this does, step by step:

1. Walk every PDB in structure/pdb_cache/.
2. Extract the backbone CA atoms -- one per residue -- recording the three-letter
   residue name, the 1-based residue number, (x, y, z) and pLDDT (which AlphaFold
   stashes in the B-factor column, 0-100).
3. Convert each three-letter code to its one-letter amino acid.
4. Compare the PDB's full sequence against the FASTA we gave ESM-2 earlier. If any
   residue disagrees -- not just the labelled lysines, the ENTIRE sequence must
   match -- the whole protein is dropped. A one-off mismatch anywhere would mean
   the structure describes a slightly different protein, and any truncation we
   do later would then put sites at the wrong coordinates.
5. For the proteins that pass, write every residue's row to one gzipped CSV.

Why per-residue rather than per-lysine: the user picked "every residue's CA" so
the structure is available for anything downstream (per-site neighbourhoods,
pairwise distances, ESM3 training, etc.).
"""
import argparse
import csv
import glob
import gzip
import os
import sys


# standard 20 + the few extras AlphaFold occasionally emits (selenocysteine,
# pyrrolysine). Everything else -> treat as mismatch, which drops the protein.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}


def load_fasta(path):
    """Standard UniProt FASTA parser, same rule the earlier scripts use."""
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


def parse_pdb_ca(path):
    """Yield (res_num, three_letter, x, y, z, pLDDT) for each CA in the first model.

    We only read ATOM records with atom name 'CA'. AlphaFold PDBs have one chain,
    one model, and residues numbered 1..L. If the file has MODEL cards (we stop at
    the first ENDMDL) we still only emit one model -- AlphaFold files are
    single-model, but this is defensive.
    """
    in_model = True
    with open(path) as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                in_model = False
            if not in_model:
                continue
            if not line.startswith("ATOM"):
                continue
            # PDB fixed-width columns -- not whitespace-split, to be safe
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt_loc = line[16].strip()
            if alt_loc and alt_loc != "A":
                continue        # skip alternate conformations, keep the first
            resname = line[17:20].strip()
            resnum = int(line[22:26])
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            plddt = float(line[60:66])
            yield resnum, resname, x, y, z, plddt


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

    kept_rows = []                      # the surviving (acc, pos, res, x, y, z, pLDDT)
    report = []                         # one row per attempted protein
    kept = dropped_mismatch = dropped_missing = dropped_parseerr = 0
    plddt_sum = plddt_n = 0

    for i, path in enumerate(pdbs, 1):
        acc = os.path.basename(path)[:-4]
        if acc not in fasta:
            dropped_missing += 1
            report.append((acc, "no_fasta", 0, 0, ""))
            continue
        fasta_seq = fasta[acc]

        try:
            atoms = list(parse_pdb_ca(path))
        except Exception as e:
            dropped_parseerr += 1
            report.append((acc, "parse_error", 0, 0, str(e)[:120]))
            continue

        if not atoms:
            dropped_parseerr += 1
            report.append((acc, "no_ca", 0, 0, ""))
            continue

        # ---------------- strict sequence check ------------------------------
        if len(atoms) != len(fasta_seq):
            dropped_mismatch += 1
            report.append((acc, "length_mismatch", len(atoms), len(fasta_seq), ""))
            continue

        bad = []
        for pos, (resnum, resname, *_) in enumerate(atoms, 1):
            if resnum != pos:
                bad.append(f"numbering@{pos}:{resnum}")
                break
            one = THREE_TO_ONE.get(resname)
            if one is None:
                bad.append(f"unknown@{pos}:{resname}")
                break
            if one != fasta_seq[pos - 1]:
                bad.append(f"{resname}->{one} vs {fasta_seq[pos-1]}@{pos}")
                break
        if bad:
            dropped_mismatch += 1
            report.append((acc, "seq_mismatch", len(atoms), len(fasta_seq), bad[0]))
            continue

        # ---------------- keep every residue ---------------------------------
        for resnum, resname, x, y, z, plddt in atoms:
            kept_rows.append((acc, resnum, resname, round(x, 3), round(y, 3),
                              round(z, 3), round(plddt, 2)))
            plddt_sum += plddt; plddt_n += 1
        kept += 1
        report.append((acc, "ok", len(atoms), len(fasta_seq), ""))

        if i % 500 == 0 or i == len(pdbs):
            print(f"  {i:5,}/{len(pdbs):,}  kept {kept:,}  "
                  f"dropped seq {dropped_mismatch:,}  "
                  f"parse {dropped_parseerr:,}  no-fasta {dropped_missing:,}",
                  flush=True)

    # ---------------- write outputs ------------------------------------------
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
    print(f"\n{'='*60}\nsummary")
    print(f"  proteins in cache     : {len(pdbs):,}")
    print(f"  kept                  : {kept:,}  ({kept/max(len(pdbs),1):.1%})")
    print(f"  dropped (seq mismatch): {dropped_mismatch:,}")
    print(f"  dropped (parse error) : {dropped_parseerr:,}")
    print(f"  dropped (no FASTA)    : {dropped_missing:,}")
    print(f"  total residues kept   : {len(kept_rows):,}")
    print(f"  mean pLDDT across kept: {plddt_sum/max(plddt_n,1):.1f}")
    print(f"  output                : {args.out}  ({size_mb:.1f} MB)")
    print(f"  per-protein report    : {args.report}")


if __name__ == "__main__":
    main()
