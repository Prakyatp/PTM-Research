#!/usr/bin/env python3
"""Build the LOW level for each dataset.

Definition agreed with Dr. Dukka (WhatsApp, 2026-10-10/14):

    LOW  ->  unfiltered_{DS}.csv
             -> delete the verified negatives completely
             -> keep the positives
             -> create new negatives: EVERY lysine that is not a positive
             -> random undersample the negatives until #neg == #pos

There is deliberately NO trypsin / positional balancing in Low. A random 1:1 undersample would
undo it anyway, which is exactly the point Prakyat raised and the professor confirmed.

Low cannot contain an ambiguous site. Created negatives are defined as the lysines that are NOT
positives, so the two sets cannot overlap -- this is asserted below, not assumed. Note that the
raw unfiltered files DO contain sites carrying both labels (PXD 287, MSV7 591, MSV8 708); the
"keep the positives, delete the negatives" rule resolves every one of them to Positive.

Negatives are drawn `--draws` times with different seeds, so downstream each run can use its own
sample and the error bars reflect the random undersampling, not just the model initialisation.

Output: outputs/{DS}_low_draw{n}.csv  with UniProt, Position_Old, Target, k_first, k_second_last
The flag columns are synthetic and diagnostic only -- nothing is balanced on them. They exist so
a "positional flags alone" baseline can be measured later, since the trypsin artefact is no
longer corrected for in Low.
"""
import argparse
import bisect
import gzip
import os
import sys

import numpy as np
import pandas as pd

SITE_RESIDUE = "K"
DATASETS = ("PXD", "MSV7", "MSV8")


def load_fasta(path):
    """UniProt FASTA -> {accession: sequence}. Same header rule as PXD/done/1_extract.py."""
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


def normalize(df):
    """Column spellings differ across the six files ('Number of Scans' vs 'number_of_scans')."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def cleavage_sites(seq):
    """1-based positions j where trypsin cuts after seq[j-1]: residue is K/R and next is not P."""
    n = len(seq)
    return [j for j in range(1, n + 1)
            if seq[j - 1] in ("K", "R") and not (j < n and seq[j] == "P")]


def peptide_flags(seq, pos, cuts):
    """K_first / K_second_last from the peptide spanning a missed-cleavage K at 1-based pos.

    The site was never observed, so the peptide it WOULD have produced is reconstructed: it runs
    from just after the nearest tryptic cut on the left to the nearest cut on the right, with the
    site itself treated as a missed cleavage. Flags are then read off with the same formula the
    real pipeline uses. Reproduces the recorded flags on real curated sites 95.6-97.9% (K_first)
    and 90.8-97.1% (K_second_last).
    """
    n = len(seq)
    i = bisect.bisect_left(cuts, pos)
    start = cuts[i - 1] + 1 if i > 0 else 1
    j = bisect.bisect_right(cuts, pos)
    end = cuts[j] if j < len(cuts) else n
    pep = seq[start - 1:end]
    kf = 1 if len(pep) >= 1 and pep[0] == SITE_RESIDUE else 0
    ks = 1 if len(pep) >= 2 and pep[-2] == SITE_RESIDUE else 0
    return kf, ks


def build(ds, data_dir, fasta, draws, out_dir):
    path = f"{data_dir}/unfiltered_{ds}.csv"
    d = normalize(pd.read_csv(path))
    for col in ("protein_id", "protein_pos", "label"):
        if col not in d.columns:
            sys.exit(f"{path}: missing required column '{col}'")
    n_rows = len(d)

    in_fasta = d.protein_id.isin(fasta)
    if not in_fasta.all():
        print(f"  WARNING: {int((~in_fasta).sum()):,} rows dropped, protein not in FASTA")
        d = d[in_fasta]

    n_both = int((d.groupby(["protein_id", "protein_pos"]).label.nunique() > 1).sum())

    # keep the positives (one row per site), delete the verified negatives
    pos = d[d.label == "Positive"].drop_duplicates(["protein_id", "protein_pos"])
    posset = set(zip(pos.protein_id, pos.protein_pos))
    n_deleted = int((d.label == "Negative").sum())
    proteins = sorted(set(d.protein_id))

    print(f"  unfiltered rows            : {n_rows:,}")
    print(f"  sites with BOTH labels     : {n_both:,}  -> resolved to Positive by the keep/delete rule")
    print(f"  positives kept             : {len(posset):,} sites")
    print(f"  verified negatives DELETED : {n_deleted:,} rows")
    print(f"  proteins                   : {len(proteins):,}")

    bad = [(p, q) for p, q in posset
           if not (1 <= q <= len(fasta[p]) and fasta[p][q - 1] == SITE_RESIDUE)]
    assert not bad, f"{len(bad)} positives are not a {SITE_RESIDUE} at a 1-based position: {bad[:5]}"

    # create a negative at every lysine that is not a positive
    pool, flags = [], {}
    for pid in proteins:
        seq = fasta[pid]
        cuts = cleavage_sites(seq)
        for i, ch in enumerate(seq, 1):
            if ch != SITE_RESIDUE or (pid, i) in posset:
                continue
            pool.append((pid, i))
            flags[(pid, i)] = peptide_flags(seq, i, cuts)
    assert not set(pool) & posset, "a created negative landed on a positive site"
    print(f"  created negatives (pool)   : {len(pool):,}  "
          f"({len(pool)/max(len(posset),1):.0f} per positive)")

    for pid, q in posset:
        flags[(pid, q)] = peptide_flags(fasta[pid], q, cleavage_sites(fasta[pid]))

    pos_rows = sorted(posset)
    written = []
    for draw in range(draws):
        rng = np.random.default_rng(draw)
        pick = rng.choice(len(pool), size=min(len(pool), len(pos_rows)), replace=False)
        neg_rows = [pool[i] for i in pick]
        rows = [(p, q, "Positive") for p, q in pos_rows] + \
               [(p, q, "Negative") for p, q in neg_rows]
        t = pd.DataFrame(rows, columns=["UniProt", "Position_Old", "Target"])
        t["k_first"] = [flags[(p, q)][0] for p, q in zip(t.UniProt, t.Position_Old)]
        t["k_second_last"] = [flags[(p, q)][1] for p, q in zip(t.UniProt, t.Position_Old)]

        n_pos = int((t.Target == "Positive").sum())
        n_neg = int((t.Target == "Negative").sum())
        assert n_pos == n_neg, f"not 1:1 -- {n_pos} positive vs {n_neg} negative"
        assert not t.duplicated(["UniProt", "Position_Old"]).any(), "duplicate site in Low"
        out = f"{out_dir}/{ds}_low_draw{draw}.csv"
        t.to_csv(out, index=False)
        written.append(out)
        print(f"  draw {draw}: {n_pos:,} pos / {n_neg:,} neg = {len(t):,} sites -> {out}")

    # how much of the tryptic artefact survives, now that nothing corrects for it
    t0 = pd.read_csv(written[0])
    p, nmask = t0.Target == "Positive", t0.Target == "Negative"
    print(f"  diagnostic -- K_first       pos {t0.k_first[p].mean():.2%} vs neg {t0.k_first[nmask].mean():.2%}")
    print(f"  diagnostic -- K_second_last pos {t0.k_second_last[p].mean():.2%} vs neg {t0.k_second_last[nmask].mean():.2%}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--draws", type=int, default=3,
                    help="independent random undersamples of the created negatives")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fasta = load_fasta(args.fasta)
    print(f"FASTA: {len(fasta):,} proteins\n")
    for ds in args.datasets:
        print(f"===== {ds}")
        build(ds, args.data_dir, fasta, args.draws, args.out_dir)
        print()


if __name__ == "__main__":
    main()
