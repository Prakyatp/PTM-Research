#!/usr/bin/env python3
"""Verify PDB sequences, then write each surviving protein's N, CA, C per residue.

Why N, CA, C and not just CA: ESM3's structure tokenizer (esm/models/vqvae.py,
line 213) asserts `coords.size(-2) == 3, "need N, CA, C"`. The frame it builds
per residue needs all three atoms -- CA is the origin, N and C define the
orientation. CA-only means no frame can be built, and line 317 of that file
zeros out any residue with no frame, silencing the whole structure track.

Procedure per PDB:

  1. Parse SEQRES, translate three-letter codes, verify against our FASTA.
  2. Parse ATOM block. For each residue number, collect N + CA + C.
  3. Drop any protein missing even one of {N, CA, C} on even one residue.
  4. Write one row per residue: UniProt, Position, residue, 9 coordinates, pLDDT.

The old CA-only file (structure/alphafold_coords.csv.gz) is NOT overwritten; the
new file at structure/alphafold_backbone.csv.gz lives beside it so we can
rerun the CA-only extraction for comparison if ever needed.
"""
import argparse
import csv
import glob
import gzip
import os
from collections import defaultdict


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}

BACKBONE_ATOMS = ("N", "CA", "C")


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
    three = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("SEQRES"):
                continue
            three.extend(line[19:].split())
    return three


def parse_backbone_atoms(path):
    """Return dict {resnum: {"resname": str, "N": (x,y,z,plddt), "CA": (...), "C": (...)}}.

    Residues missing any of N/CA/C are reported so the caller can drop the protein.
    """
    rec = defaultdict(dict)
    in_model = True
    with open(path) as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                in_model = False
            if not (in_model and line.startswith("ATOM")):
                continue
            atom = line[12:16].strip()
            if atom not in BACKBONE_ATOMS:
                continue
            alt = line[16].strip()
            if alt and alt != "A":
                continue
            resname = line[17:20].strip()
            resnum = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            plddt = float(line[60:66])
            if "resname" not in rec[resnum]:
                rec[resnum]["resname"] = resname
            rec[resnum][atom] = (x, y, z, plddt)
    return rec


def verify(seqres_three, rec, fasta_seq):
    if len(seqres_three) != len(fasta_seq):
        return False, f"seqres_len {len(seqres_three)} vs fasta_len {len(fasta_seq)}"
    for i, three in enumerate(seqres_three):
        one = THREE_TO_ONE.get(three)
        if one is None:
            return False, f"unknown_residue@{i+1}:{three}"
        if one != fasta_seq[i]:
            return False, f"seqres@{i+1}:{three}->{one} vs fasta:{fasta_seq[i]}"

    # ATOM block residues must cover positions 1..L and match the FASTA residue
    L = len(fasta_seq)
    if sorted(rec.keys()) != list(range(1, L + 1)):
        got = sorted(rec.keys())
        return False, f"atom_numbering: got {len(got)} residues, first={got[:3]}, last={got[-3:]}"
    for i in range(1, L + 1):
        slot = rec[i]
        one = THREE_TO_ONE.get(slot.get("resname", ""))
        if one is None or one != fasta_seq[i - 1]:
            return False, f"atom@{i}:{slot.get('resname')} vs fasta:{fasta_seq[i-1]}"
        missing = [a for a in BACKBONE_ATOMS if a not in slot]
        if missing:
            return False, f"missing@{i}:{missing}"
    return True, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="structure/pdb_cache")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out", default="structure/alphafold_backbone.csv.gz")
    ap.add_argument("--report", default="structure/parse_backbone_report.csv")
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
            rec = parse_backbone_atoms(path)
        except Exception as e:
            dropped["parse_error"] += 1
            report.append((acc, "parse_error", 0, len(fasta_seq), str(e)[:120]))
            continue

        if not seqres or not rec:
            dropped["parse_error"] += 1
            report.append((acc, "parse_error", len(seqres), len(fasta_seq),
                           "empty seqres or atoms"))
            continue

        ok, reason = verify(seqres, rec, fasta_seq)
        if not ok:
            dropped["seq_mismatch"] += 1
            report.append((acc, "seq_mismatch", len(seqres), len(fasta_seq), reason))
            continue

        for resnum in range(1, len(fasta_seq) + 1):
            slot = rec[resnum]
            three = slot["resname"]
            n = slot["N"]; ca = slot["CA"]; c = slot["C"]
            kept_rows.append((acc, resnum, three,
                              round(n[0], 3), round(n[1], 3), round(n[2], 3),
                              round(ca[0], 3), round(ca[1], 3), round(ca[2], 3),
                              round(c[0], 3), round(c[1], 3), round(c[2], 3),
                              round(ca[3], 2)))         # pLDDT from CA
            plddt_sum += ca[3]; plddt_n += 1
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
        w.writerow(["UniProt", "Position", "residue_3",
                    "N_x", "N_y", "N_z",
                    "CA_x", "CA_y", "CA_z",
                    "C_x", "C_y", "C_z",
                    "pLDDT"])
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
