#!/usr/bin/env python3
"""Build the HIGH level for each dataset.

HIGH is filtered_balanced_{DS}.csv used as it stands. Nothing is rebuilt and nothing is
rebalanced -- the trypsin/positional balancing was already applied when those files were made,
and Dukka was explicit: "dont mix it with filtered (or high).. be careful not to touch the
filtered file".

The one thing that cannot be left alone is contradictory sites: lysines that appear in the file
as BOTH Positive and Negative (PXD 160, MSV7 387, MSV8 618). The same residue has one embedding,
so it cannot carry two opposite labels. Two variants are produced:

    A : contradictory sites become Positive  (acetylation was observed there at least once)
    B : contradictory sites are dropped

Variant A recovers exactly the positive count in the original file (PXD 1,323 / MSV7 2,213 /
MSV8 8,535), which confirms those sites are positives that also picked up negative evidence.
A also matches how LOW resolves the same conflict -- build_low.py keeps positive rows and
deletes negative ones -- so A is the like-for-like comparison and B is the stricter one.

Output: outputs/{DS}_high_{A,B}.csv with the same columns build_low.py writes, so both levels
load identically downstream:
    UniProt, Position_Old, Target, k_first, k_second_last
plus k_first_recorded / k_second_last_recorded, the values already in the file.

k_first / k_second_last are recomputed synthetically here, by the same rule used for Low's
created negatives, purely so a "positional flags alone" baseline is measured the same way on
both levels. Nothing is balanced on them. The file's own values are preserved alongside.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_low import (DATASETS, SITE_RESIDUE, cleavage_sites, load_fasta, normalize,
                       peptide_flags)

SITE_KEY = ["protein_id", "protein_pos"]


def build(ds, data_dir, fasta, out_dir):
    path = f"{data_dir}/filtered_balanced_{ds}.csv"
    d = normalize(pd.read_csv(path))
    for col in ("protein_id", "protein_pos", "label"):
        if col not in d.columns:
            sys.exit(f"{path}: missing required column '{col}'")
    n_rows = len(d)

    in_fasta = d.protein_id.isin(fasta)
    if not in_fasta.all():
        print(f"  WARNING: {int((~in_fasta).sum()):,} rows dropped, protein not in FASTA")
        d = d[in_fasta]

    # Collapse to one row per site, flagging the ones that carry both labels.
    lab = d.groupby(SITE_KEY).label.agg(
        lambda s: s.iloc[0] if s.nunique() == 1 else "Ambiguous")
    sites = d.drop_duplicates(SITE_KEY).set_index(SITE_KEY)
    sites["label"] = lab
    sites = sites.reset_index()
    n_amb = int((sites.label == "Ambiguous").sum())
    print(f"  rows {n_rows:,} -> {len(sites):,} distinct sites | contradictory: {n_amb:,}")

    bad = [(p, q) for p, q in zip(sites.protein_id, sites.protein_pos)
           if not (1 <= q <= len(fasta[p]) and fasta[p][q - 1] == SITE_RESIDUE)]
    assert not bad, f"{len(bad)} sites are not a {SITE_RESIDUE} at a 1-based position: {bad[:5]}"

    cuts = {p: cleavage_sites(fasta[p]) for p in set(sites.protein_id)}
    flags = [peptide_flags(fasta[p], int(q), cuts[p])
             for p, q in zip(sites.protein_id, sites.protein_pos)]

    written = {}
    for variant in ("A", "B"):
        t = sites.copy()
        if variant == "A":
            t["label"] = t.label.replace("Ambiguous", "Positive")
            f = flags
        else:
            keep = (t.label != "Ambiguous").values
            t = t[keep]
            f = [x for x, k in zip(flags, keep) if k]

        out = pd.DataFrame({
            "UniProt": t.protein_id.values,
            "Position_Old": t.protein_pos.values,
            "Target": t.label.values,
            "k_first": [a for a, _ in f],
            "k_second_last": [b for _, b in f],
            "k_first_recorded": t.get("k_first", pd.Series([np.nan] * len(t))).values,
            "k_second_last_recorded": t.get("k_second_last", pd.Series([np.nan] * len(t))).values,
        })
        assert out.Target.isin(["Positive", "Negative"]).all(), f"{ds} {variant}: stray label"
        assert not out.duplicated(["UniProt", "Position_Old"]).any(), f"{ds} {variant}: duplicate site"

        path_out = f"{out_dir}/{ds}_high_{variant}.csv"
        out.to_csv(path_out, index=False)
        written[variant] = out
        n_pos = int((out.Target == "Positive").sum())
        n_neg = int((out.Target == "Negative").sum())
        print(f"  variant {variant}: {n_pos:,} pos / {n_neg:,} neg = {len(out):,} sites "
              f"(1:{n_neg/max(n_pos,1):.2f})  -> {path_out}")

    a, b = written["A"], written["B"]
    assert len(a) - len(b) == n_amb, "variant A/B size difference does not equal the ambiguous count"
    agree_kf = float((a.k_first == a.k_first_recorded).mean())
    agree_ks = float((a.k_second_last == a.k_second_last_recorded).mean())
    print(f"  synthetic vs recorded flags: K_first {agree_kf:.1%}, K_second_last {agree_ks:.1%} agree")
    p = a.Target == "Positive"
    print(f"  diagnostic -- K_first       pos {a.k_first[p].mean():.2%} vs neg {a.k_first[~p].mean():.2%}")
    print(f"  diagnostic -- K_second_last pos {a.k_second_last[p].mean():.2%} vs neg {a.k_second_last[~p].mean():.2%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fasta = load_fasta(args.fasta)
    print(f"FASTA: {len(fasta):,} proteins\n")
    for ds in args.datasets:
        print(f"===== {ds}")
        build(ds, args.data_dir, fasta, args.out_dir)
        print()


if __name__ == "__main__":
    main()
