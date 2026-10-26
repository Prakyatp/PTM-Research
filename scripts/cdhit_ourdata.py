#!/usr/bin/env python3
"""Run CD-HIT on OUR data, split 80/20 by cluster, balance to 1:1.

Reproduces on our own data exactly what Dukka did to his: cluster once at 0.7, split the
de-duplicated proteins 80/20 at the protein level, and derive every level from that one
split so cross-testing is leak-free by construction.

The point of the comparison: our pre-CD-HIT run scored better than his CD-HIT'd data.
Rebalancing his data to 1:1 recovered 55-75% of the gap. This isolates what remains --
if our data clustered and balanced lands on his rebalanced numbers, CD-HIT accounts for
the rest; if it stays high, the difference is in how the data was built.

STEPS
  1. write every protein in our level tables to a FASTA
  2. cd-hit -c 0.7 -n 5           (same threshold he used)
  3. parse the .clstr file into clusters
  4. assign WHOLE CLUSTERS to train or test, 80/20 by protein count, so a protein and
     all its near-identical relatives always land on the same side
  5. apply that split to our level tables and undersample each to exactly 1:1

Needs cd-hit:   conda install -y -c bioconda cd-hit
Output: testing/levels_ourdata_cdhit.csv.gz  (+ the FASTA and .clstr, for the record)
"""
import argparse
import glob
import gzip
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

DATASETS = ("PXD", "MSV7", "MSV8")
LEVELS = ("low", "high")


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


def parse_clstr(path):
    """CD-HIT's .clstr file -> {protein: cluster id}."""
    member_of, cluster = {}, -1
    with open(path) as fh:
        for line in fh:
            if line.startswith(">Cluster"):
                cluster = int(line.split()[1])
            elif ">" in line:
                name = line.split(">", 1)[1].split("...")[0].strip()
                member_of[name] = cluster
    return member_of


def balance_group(df, rng):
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
    ap.add_argument("--our_dir", default="outputs")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--work_dir", default="testing/cdhit")
    ap.add_argument("--out", default="testing/levels_ourdata_cdhit.csv.gz")
    ap.add_argument("--identity", type=float, default=0.7, help="the threshold he used")
    ap.add_argument("--test_fraction", type=float, default=0.20)
    ap.add_argument("--high_variant", default="B", choices=("A", "B"))
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="controls the cluster shuffle")
    ap.add_argument("--no_balance", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # ---- 1. every protein our level tables mention --------------------------------
    files = sorted(glob.glob(f"{args.our_dir}/*_low_draw*.csv")
                   + glob.glob(f"{args.our_dir}/*_high_*.csv"))
    if not files:
        sys.exit(f"no level tables in {args.our_dir}/")
    proteins = set()
    for f in files:
        proteins |= set(pd.read_csv(f, usecols=["UniProt"]).UniProt)
    fasta = load_fasta(args.fasta)
    proteins = sorted(p for p in proteins if p in fasta)
    print(f"{len(files)} level tables -> {len(proteins):,} distinct proteins to cluster")

    fa_path = f"{args.work_dir}/our_proteins.fasta"
    with open(fa_path, "w") as fh:
        for p in proteins:
            fh.write(f">{p}\n{fasta[p]}\n")

    # ---- 2. cluster -----------------------------------------------------------------
    out_prefix = f"{args.work_dir}/clusters_c{args.identity}"
    clstr = out_prefix + ".clstr"
    if os.path.exists(clstr):
        print(f"reusing existing {clstr}")
    else:
        if shutil.which("cd-hit") is None:
            sys.exit("cd-hit not found.  conda install -y -c bioconda cd-hit")
        # -n 5 is the word length CD-HIT requires for thresholds in 0.7-1.0
        cmd = ["cd-hit", "-i", fa_path, "-o", out_prefix,
               "-c", str(args.identity), "-n", "5", "-M", "4000", "-T", "4", "-d", "0"]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    cluster_of = parse_clstr(clstr)
    missing = [p for p in proteins if p not in cluster_of]
    assert not missing, f"{len(missing)} proteins absent from the .clstr, e.g. {missing[:3]}"
    n_clusters = len(set(cluster_of.values()))
    sizes = pd.Series(list(cluster_of.values())).value_counts()
    print(f"\n{len(proteins):,} proteins -> {n_clusters:,} clusters at {args.identity:.0%} identity")
    print(f"  clusters with >1 member: {(sizes > 1).sum():,}")
    print(f"  proteins absorbed into a cluster with others: {len(proteins) - n_clusters:,}")
    print(f"  largest cluster: {sizes.max()} proteins")

    # ---- 3. assign WHOLE clusters to train or test ----------------------------------
    rng = np.random.default_rng(args.seed)
    members = {}
    for p, c in cluster_of.items():
        members.setdefault(c, []).append(p)
    order = rng.permutation(sorted(members))
    target = int(len(proteins) * args.test_fraction)
    test_proteins, n = set(), 0
    for c in order:
        if n >= target:
            break
        test_proteins |= set(members[c])
        n += len(members[c])
    side = {p: ("test" if p in test_proteins else "train") for p in proteins}
    n_test = sum(1 for v in side.values() if v == "test")
    print(f"\nsplit: {len(proteins)-n_test:,} train / {n_test:,} test proteins "
          f"({n_test/len(proteins):.1%} test), whole clusters kept together")

    # ---- 4. apply to our tables and balance ----------------------------------------
    out = []
    print(f"\n{'dataset':8s} {'level':5s} {'draw':4s} | {'ours':>8s} {'train':>8s} {'test':>7s}"
          f" | {'bal train':>10s} {'bal test':>9s}")
    for dataset in DATASETS:
        for level in LEVELS:
            for draw in range(args.draws):
                path = (f"{args.our_dir}/{dataset}_low_draw{draw}.csv" if level == "low"
                        else f"{args.our_dir}/{dataset}_high_{args.high_variant}.csv")
                t = pd.read_csv(path)[["UniProt", "Position_Old", "Target"]]
                n_before = len(t)
                t = t[t.UniProt.isin(side)].copy()
                t["split"] = t.UniProt.map(side)

                parts, raw = [], {}
                for split in ("train", "test"):
                    s = t[t.split == split]
                    raw[split] = len(s)
                    if not args.no_balance:
                        seed = draw if split == "train" else 1000 + draw
                        s = balance_group(s, np.random.default_rng(seed))
                    parts.append(s)
                kept = pd.concat(parts)
                kept["dataset"], kept["level"], kept["draw"] = dataset, level, draw
                out.append(kept)
                print(f"{dataset:8s} {level:5s} {draw:4d} | {n_before:8,} {raw['train']:8,} "
                      f"{raw['test']:7,} | {int((kept.split=='train').sum()):10,} "
                      f"{int((kept.split=='test').sum()):9,}")
        print()

    final = pd.concat(out, ignore_index=True)[
        ["dataset", "level", "split", "draw", "UniProt", "Position_Old", "Target"]]

    # ---- 5. verify -------------------------------------------------------------------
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
                    assert not set(tr.UniProt) & set(te.UniProt), \
                        f"{dataset} {tr_lv}->{te_lv} draw {draw}: protein leaked"
                    # the stronger claim: no CLUSTER spans the two sides either
                    assert not ({cluster_of[p] for p in tr.UniProt}
                                & {cluster_of[p] for p in te.UniProt}), \
                        f"{dataset} {tr_lv}->{te_lv} draw {draw}: a CLUSTER spans train and test"
    print("no duplicated sites; no protein AND no cluster shared between any train and test set")

    final.to_csv(args.out, index=False, compression="gzip")
    print(f"\nwrote {args.out}  {len(final):,} rows  {os.path.getsize(args.out)/1e6:.1f} MB")
    print("\nThese sites come from our own level tables, so train against the embedding store\n"
          "built for them, not the CD-HIT one.")


if __name__ == "__main__":
    main()
