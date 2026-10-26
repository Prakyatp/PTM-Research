#!/usr/bin/env python3
"""Build 1:1 balanced copies of the level tables, for the class-ratio experiment.

WHY THIS EXISTS
---------------
The earlier (pre-CD-HIT) run forced Low to exactly 1:1 by random undersampling.
Dukka's data leaves Low at 19-35 negatives per positive. Between the two runs, MCC on
the Low cells fell ~60% while AUROC fell only ~5% -- the signature of a class-ratio
effect rather than a data-quality one.

This materialises the test: every train and test set undersampled to exactly 1:1,
with the proteins, the CD-HIT clustering and the train/test splits left untouched.
The only thing that changes is the ratio.

Nothing new needs embedding. These tables are a SUBSET of the sites already in
data_cdhit/embeddings.npy, so training points at the same embedding matrix.

Three independent draws are written (draw 0, 1, 2) so a run can use its own sample and
the error bars cover which negatives happened to be kept.

Output: testing/levels_balanced.csv.gz
"""
import argparse
import os

import numpy as np
import pandas as pd

LEVELS = ("low", "high")
SPLITS = ("train", "test")


def balance_group(df, rng):
    """Keep every member of the minority class, sample the majority down to match."""
    pos = df[df.Target == "Positive"]
    neg = df[df.Target == "Negative"]
    n = min(len(pos), len(neg))
    keep_pos = pos.iloc[rng.choice(len(pos), size=n, replace=False)]
    keep_neg = neg.iloc[rng.choice(len(neg), size=n, replace=False)]
    return pd.concat([keep_pos, keep_neg])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default="data_cdhit/levels.csv.gz")
    ap.add_argument("--out_dir", default="testing")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--ambiguous", choices=("drop", "positive"), default="drop")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    labels = pd.read_csv(args.levels)
    if args.ambiguous == "drop":
        labels = labels[labels.Target != "Ambiguous"]
    else:
        labels = labels.copy()
        labels.loc[labels.Target == "Ambiguous", "Target"] = "Positive"

    datasets = [d for d in ("PXD", "MSV7", "MSV8", "Merged") if d in set(labels.dataset)]
    print(f"ambiguous -> {args.ambiguous} | datasets: {', '.join(datasets)}\n")

    out = []
    print(f"{'dataset':8s} {'level':5s} {'split':5s} {'before':>22s}      {'after (1:1)':>16s}")
    for dataset in datasets:
        for level in LEVELS:
            for split in SPLITS:
                group = labels[(labels.dataset == dataset) & (labels.level == level)
                               & (labels.split == split)]
                n_pos = int((group.Target == "Positive").sum())
                n_neg = int((group.Target == "Negative").sum())
                for draw in range(args.draws):
                    # train and test get different seeds so a draw never pairs the
                    # same arbitrary sample on both sides
                    seed = draw if split == "train" else 1000 + draw
                    b = balance_group(group, np.random.default_rng(seed))
                    b = b.assign(draw=draw)
                    out.append(b)
                kept = min(n_pos, n_neg)
                print(f"{dataset:8s} {level:5s} {split:5s} "
                      f"{len(group):8,} ({n_pos:,}p / {n_neg:,}n)   ->   "
                      f"{2*kept:7,} ({kept:,}/{kept:,})")
        print()

    balanced = pd.concat(out, ignore_index=True)

    # checks: exact 1:1 everywhere, no duplicated sites inside a draw, no leakage
    counts = balanced.groupby(["dataset", "level", "split", "draw"]).Target.value_counts().unstack()
    assert (counts["Positive"] == counts["Negative"]).all(), "a group is not 1:1"
    dups = balanced.duplicated(["dataset", "level", "split", "draw",
                                "UniProt", "Position_Old"]).sum()
    assert dups == 0, f"{dups} duplicated sites"
    for dataset in datasets:
        s = balanced[balanced.dataset == dataset]
        for tr_lv in LEVELS:
            for te_lv in LEVELS:
                for draw in range(args.draws):
                    tr = s[(s.level == tr_lv) & (s.split == "train") & (s.draw == draw)]
                    te = s[(s.level == te_lv) & (s.split == "test") & (s.draw == draw)]
                    shared = set(tr.UniProt) & set(te.UniProt)
                    assert not shared, f"{dataset} {tr_lv}->{te_lv} draw {draw}: leakage"
    print("checks passed: every group exactly 1:1, no duplicate sites, no protein "
          "shared between any train and any test set")

    path = f"{args.out_dir}/levels_balanced.csv.gz"
    balanced.to_csv(path, index=False, compression="gzip")
    print(f"\nwrote {path}  {len(balanced):,} rows  {os.path.getsize(path)/1e6:.1f} MB")
    print("\nThese sites are a subset of data_cdhit/embeddings.npy -- nothing new to embed.")


if __name__ == "__main__":
    main()
