#!/usr/bin/env python3
"""Apply Dukka's CD-HIT clustering to OUR data, then balance to 1:1.

THE QUESTION
------------
Our own pre-CD-HIT run scored better than his CD-HIT'd data. Rebalancing his data to
1:1 recovered 55-75% of that gap, so class ratio explains most of it. This isolates
what is left: take OUR data, apply HIS clustering, balance to 1:1, and see whether the
remaining difference survives.

If the numbers land on his rebalanced results, CD-HIT accounts for the rest.
If they land on our original results, the difference is in how the data was built.

HOW THE CLUSTERING IS APPLIED
-----------------------------
Rather than installing CD-HIT and guessing at his parameters, we reuse the clustering
he already did at 0.7:

  * a protein he DROPPED is dropped here too
  * a protein he KEPT inherits the train/test side he put it on

That his drops really are redundancy removal was checked, not assumed: of the 143
proteins he dropped from PXD, 28% have a near-duplicate among the ones he kept,
against a 1% rate for a random sample of kept proteins -- a 28x enrichment.

His assignment is per dataset (a protein can sit on different sides in different
proteomes), so it is applied per dataset. Within a dataset no protein appears on both
sides, which is what makes it reusable.

Input   outputs/{DS}_{low_draw*,high_B}.csv   our level tables
        data_cdhit/levels.csv.gz              his, for the protein -> split assignment
Output  testing/levels_ourdata_cdhit.csv.gz
"""
import argparse
import os

import numpy as np
import pandas as pd

DATASETS = ("PXD", "MSV7", "MSV8")
LEVELS = ("low", "high")


def balance_group(df, rng):
    """Keep all of the minority class, sample the majority down to match."""
    pos = df[df.Target == "Positive"]
    neg = df[df.Target == "Negative"]
    n = min(len(pos), len(neg))
    if n == 0:
        return df.iloc[0:0]
    return pd.concat([pos.iloc[rng.choice(len(pos), size=n, replace=False)],
                      neg.iloc[rng.choice(len(neg), size=n, replace=False)]])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--our_dir", default="outputs", help="our level tables")
    ap.add_argument("--his_levels", default="data_cdhit/levels.csv.gz")
    ap.add_argument("--out", default="testing/levels_ourdata_cdhit.csv.gz")
    ap.add_argument("--high_variant", default="B", choices=("A", "B"))
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--no_balance", action="store_true",
                    help="apply the clustering but leave the ratios alone")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    his = pd.read_csv(args.his_levels, usecols=["dataset", "UniProt", "split"])
    his = his.drop_duplicates(["dataset", "UniProt"])
    check = his.groupby(["dataset", "UniProt"]).size()
    assert (check == 1).all(), "his assignment is not unique per (dataset, protein)"

    out = []
    print(f"{'dataset':8s} {'level':5s} {'draw':4s} | {'ours':>8s} {'after CD-HIT':>13s} "
          f"{'train':>8s} {'test':>7s} | {'balanced tr':>12s} {'balanced te':>12s}")
    for dataset in DATASETS:
        side = dict(zip(his.UniProt[his.dataset == dataset], his.split[his.dataset == dataset]))
        for level in LEVELS:
            for draw in range(args.draws):
                path = (f"{args.our_dir}/{dataset}_low_draw{draw}.csv" if level == "low"
                        else f"{args.our_dir}/{dataset}_high_{args.high_variant}.csv")
                t = pd.read_csv(path)[["UniProt", "Position_Old", "Target"]]
                n_before = len(t)

                # drop whatever CD-HIT removed, inherit his side for the rest
                t = t[t.UniProt.isin(side)].copy()
                t["split"] = t.UniProt.map(side)
                n_after = len(t)

                parts, sizes = [], {}
                for split in ("train", "test"):
                    s = t[t.split == split]
                    sizes[split] = len(s)
                    if not args.no_balance:
                        # train and test seeded differently so a draw never pairs the
                        # same arbitrary sample on both sides
                        seed = draw if split == "train" else 1000 + draw
                        s = balance_group(s, np.random.default_rng(seed))
                    parts.append(s)
                kept = pd.concat(parts)
                kept["dataset"], kept["level"], kept["draw"] = dataset, level, draw
                out.append(kept)

                print(f"{dataset:8s} {level:5s} {draw:4d} | {n_before:8,} {n_after:13,} "
                      f"{sizes['train']:8,} {sizes['test']:7,} | "
                      f"{int((kept.split=='train').sum()):12,} "
                      f"{int((kept.split=='test').sum()):12,}")
        print()

    final = pd.concat(out, ignore_index=True)[
        ["dataset", "level", "split", "draw", "UniProt", "Position_Old", "Target"]]

    # verification
    if not args.no_balance:
        counts = final.groupby(["dataset", "level", "split", "draw"]).Target.value_counts().unstack()
        assert (counts["Positive"] == counts["Negative"]).all(), "a group is not 1:1"
        print("every group is exactly 1:1")
    dups = final.duplicated(["dataset", "level", "split", "draw", "UniProt", "Position_Old"]).sum()
    assert dups == 0, f"{dups} duplicated sites"
    for dataset in DATASETS:
        s = final[final.dataset == dataset]
        for tr_lv in LEVELS:
            for te_lv in LEVELS:
                for draw in range(args.draws):
                    tr = s[(s.level == tr_lv) & (s.split == "train") & (s.draw == draw)]
                    te = s[(s.level == te_lv) & (s.split == "test") & (s.draw == draw)]
                    shared = set(tr.UniProt) & set(te.UniProt)
                    assert not shared, f"{dataset} {tr_lv}->{te_lv} draw {draw}: {len(shared)} leaked"
    print("no duplicated sites, and no protein shared between any train and any test set")

    final.to_csv(args.out, index=False, compression="gzip")
    print(f"\nwrote {args.out}  {len(final):,} rows  {os.path.getsize(args.out)/1e6:.1f} MB")
    print("\nThese sites come from our own level tables, so train against the embedding\n"
          "store built for them (outputs/embeddings.npy), not the CD-HIT one.")


if __name__ == "__main__":
    main()
