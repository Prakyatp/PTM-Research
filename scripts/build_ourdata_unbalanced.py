#!/usr/bin/env python3
"""Rebuild OUR data the way Dukka built his: CD-HIT, 80/20, natural class ratios.

The earlier our-data runs forced Low to 1:1. His leaves it at 19-35 negatives per
positive. This removes that last difference so the two pipelines are directly
comparable -- if our data treated identically reproduces his numbers, the datasets are
equivalent and nothing about the construction matters.

WHAT IT DOES
  LOW   unfiltered positives + EVERY non-positive lysine as a negative.
        No undersampling, so the ratio lands where it lands (about 19-35:1).
  HIGH  filtered_balanced used as it stands, at its natural ratio.
  then  cd-hit -c 0.7 over every protein involved
        whole clusters assigned to train or test, 80/20 by protein
        seeds searched so the train and test POSITIVE RATES come out close
        (a protein-level split does not guarantee that on its own)

OUTPUT  data_allk/levels.csv.gz           dataset, level, split, site, label
        data_allk/embedding_index.csv.gz  each distinct site -> window, residue
        data_allk/sequences.csv.gz        the distinct windows to embed

Same layout as data_cdhit/, so extract_cdhit.py and train_cdhit.py work unchanged
with --data_dir data_allk.
"""
import argparse
import gzip
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

DATASETS = ("PXD", "MSV7", "MSV8")
WINDOW = 1023
HALF = (WINDOW - 1) // 2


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


def normalize(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def trim_one(seq, pos):
    """Dukka's trim_seq. 1-based in, 1-based out."""
    L = len(seq)
    if L <= WINDOW:
        return seq, pos, "full"
    if pos < WINDOW:
        return seq[:WINDOW], pos, "first"
    if pos - 1 > L - WINDOW:
        return seq[-WINDOW:], pos - (L - WINDOW), "last"
    return seq[pos - 1 - HALF: pos + HALF], HALF + 1, "middle"


def parse_clstr(path):
    member_of, cluster = {}, -1
    with open(path) as fh:
        for line in fh:
            if line.startswith(">Cluster"):
                cluster = int(line.split()[1])
            elif ">" in line:
                member_of[line.split(">", 1)[1].split("...")[0].strip()] = cluster
    return member_of


def build_levels(fasta, data_dir, high_variant, low_all_proteins=False):
    """Low = unfiltered positives + every other lysine. High = filtered_balanced as-is.

    By default the created negatives are drawn only from proteins that CONTAIN a
    positive, which is what Dukka did. Checked against his files: that choice puts us
    within 4% of his protein counts (PXD 1,011 vs his 973) and in the same ratio band
    (1:28 vs 1:35). Using every protein in the file instead roughly triples the
    negatives and pushes the ratio to 1:87-105, which is not what he has.
    """
    tables = {}
    for ds in DATASETS:
        u = normalize(pd.read_csv(f"{data_dir}/unfiltered_{ds}.csv"))
        u = u[u.protein_id.isin(fasta)]
        pos = u[u.label == "Positive"].drop_duplicates(["protein_id", "protein_pos"])
        posset = set(zip(pos.protein_id, pos.protein_pos))

        rows = [(p, q, "Positive") for p, q in sorted(posset)]
        source = sorted(set(u.protein_id)) if low_all_proteins else sorted(set(pos.protein_id))
        for pid in source:
            seq = fasta[pid]
            for i, ch in enumerate(seq, 1):
                if ch == "K" and (pid, i) not in posset:
                    rows.append((pid, i, "Negative"))
        tables[(ds, "low")] = pd.DataFrame(rows, columns=["UniProt", "Position_Old", "Target"])

        h = pd.read_csv(f"outputs/{ds}_high_{high_variant}.csv")[
            ["UniProt", "Position_Old", "Target"]]
        tables[(ds, "high")] = h[h.UniProt.isin(fasta)].reset_index(drop=True)

        lo, hi = tables[(ds, "low")], tables[(ds, "high")]
        print(f"  {ds:6s} low  {len(lo):8,} sites  "
              f"1:{(lo.Target=='Negative').sum()/(lo.Target=='Positive').sum():.1f}"
              f"   high {len(hi):7,} sites  "
              f"1:{(hi.Target=='Negative').sum()/(hi.Target=='Positive').sum():.1f}")
    return tables


def split_by_cluster(tables, cluster_of, proteins, test_fraction, tries, verbose=True):
    """Assign whole clusters to train/test, searching seeds for matched positive rates.

    A protein-level split fixes the protein count but says nothing about how the
    positives land, so train and test can end up at different ratios. We try several
    seeds and keep the one whose train/test positive rates agree best across every
    dataset and level.
    """
    members = {}
    for p, c in cluster_of.items():
        members.setdefault(c, []).append(p)
    target = int(len(proteins) * test_fraction)

    best = None
    for seed in range(tries):
        rng = np.random.default_rng(seed)
        test_proteins, n = set(), 0
        for c in rng.permutation(sorted(members)):
            if n >= target:
                break
            test_proteins |= set(members[c])
            n += len(members[c])
        side = {p: ("test" if p in test_proteins else "train") for p in proteins}

        worst = 0.0
        for (ds, lvl), t in tables.items():
            s = t.UniProt.map(side)
            for split in ("train", "test"):
                if (s == split).sum() == 0:
                    worst = 9.9
            if worst > 9:
                break
            rates = [(t.Target[s == sp] == "Positive").mean() for sp in ("train", "test")]
            # relative difference in positive rate, the thing we want small
            worst = max(worst, abs(rates[0] - rates[1]) / max(rates[0], 1e-9))
        if best is None or worst < best[0]:
            best = (worst, seed, side, n)

    worst, seed, side, n_test = best
    if verbose:
        print(f"\nbest of {tries} seeds: seed {seed}, {n_test:,} test proteins "
              f"({n_test/len(proteins):.1%}), worst train-vs-test positive-rate gap {worst:.1%}")
    return side


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out_dir", default="data_allk")
    ap.add_argument("--work_dir", default="data_allk/cdhit")
    ap.add_argument("--identity", type=float, default=0.7)
    ap.add_argument("--test_fraction", type=float, default=0.20)
    ap.add_argument("--high_variant", default="B", choices=("A", "B"))
    ap.add_argument("--low_all_proteins", action="store_true",
                    help="draw Low's created negatives from EVERY protein in the file "
                         "rather than only those containing a positive (he used the latter)")
    ap.add_argument("--seed_tries", type=int, default=40,
                    help="how many cluster shuffles to try when matching the ratios")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)

    fasta = load_fasta(args.fasta)
    print("building levels at their natural ratios:")
    tables = build_levels(fasta, args.data_dir, args.high_variant, args.low_all_proteins)

    proteins = sorted({p for t in tables.values() for p in t.UniProt})
    print(f"\n{len(proteins):,} distinct proteins across both levels")

    # ---- cluster ---------------------------------------------------------------------
    fa_path = f"{args.work_dir}/proteins.fasta"
    with open(fa_path, "w") as fh:
        for p in proteins:
            fh.write(f">{p}\n{fasta[p]}\n")
    prefix = f"{args.work_dir}/clusters_c{args.identity}"
    clstr = prefix + ".clstr"
    if os.path.exists(clstr):
        print(f"reusing {clstr}")
    else:
        if shutil.which("cd-hit") is None:
            sys.exit("cd-hit not found.  conda install -y -c bioconda cd-hit")
        cmd = ["cd-hit", "-i", fa_path, "-o", prefix, "-c", str(args.identity),
               "-n", "5", "-M", "4000", "-T", "4", "-d", "0"]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    cluster_of = parse_clstr(clstr)
    missing = [p for p in proteins if p not in cluster_of]
    assert not missing, f"{len(missing)} proteins absent from .clstr"
    # count only clusters our proteins actually land in -- the .clstr may cover more
    sizes = pd.Series([cluster_of[p] for p in proteins]).value_counts()
    print(f"{len(proteins):,} proteins -> {len(sizes):,} clusters at {args.identity:.0%}; "
          f"{(sizes>1).sum():,} clusters have >1 member, "
          f"{len(proteins)-len(sizes):,} proteins absorbed into a shared cluster")

    # ---- split -----------------------------------------------------------------------
    side = split_by_cluster(tables, cluster_of, proteins, args.test_fraction, args.seed_tries)

    out = []
    print(f"\n{'dataset':8s} {'level':5s} | {'train':>9s} {'ratio':>8s} | "
          f"{'test':>8s} {'ratio':>8s}")
    for (ds, lvl), t in sorted(tables.items()):
        t = t.copy()
        t["split"] = t.UniProt.map(side)
        t["dataset"], t["level"] = ds, lvl
        out.append(t)
        cells = []
        for sp in ("train", "test"):
            s = t[t.split == sp]
            npos = int((s.Target == "Positive").sum())
            nneg = int((s.Target == "Negative").sum())
            cells.append(f"{len(s):9,} 1:{nneg/max(npos,1):6.1f}")
        print(f"{ds:8s} {lvl:5s} | {cells[0]} | {cells[1]}")
    levels = pd.concat(out, ignore_index=True)[
        ["dataset", "level", "split", "UniProt", "Position_Old", "Target"]]

    # ---- verify ----------------------------------------------------------------------
    import itertools
    for ds in DATASETS:
        s = levels[levels.dataset == ds]
        for a, b in itertools.product(("low", "high"), repeat=2):
            tr = s[(s.level == a) & (s.split == "train")]
            te = s[(s.level == b) & (s.split == "test")]
            assert not set(tr.UniProt) & set(te.UniProt), f"{ds} {a}->{b}: protein leaked"
            assert not ({cluster_of[p] for p in tr.UniProt}
                        & {cluster_of[p] for p in te.UniProt}), f"{ds} {a}->{b}: cluster spans"
    assert not levels.duplicated(["dataset", "level", "split", "UniProt", "Position_Old"]).any()
    print("\nverified: no duplicate sites; no protein AND no cluster shared train<->test")

    # ---- embedding index + windows ----------------------------------------------------
    sites = sorted(set(zip(levels.UniProt, levels.Position_Old)))
    idx_rows, seq_of = [], {}
    for pid, po in sites:
        seq = fasta[pid]
        assert seq[po - 1] == "K", f"{pid}:{po} is not a K"
        win, pn, wtype = trim_one(seq, po)
        assert win[pn - 1] == "K" and seq[po - pn: po - pn + len(win)] == win
        idx_rows.append((pid, po, pn, wtype, win))
        seq_of.setdefault(win, len(seq_of))
    index = pd.DataFrame(idx_rows,
                         columns=["UniProt", "Position_Old", "Position_New", "window_type", "_w"])
    index["seq_id"] = index._w.map(seq_of)
    sequences = pd.DataFrame({"seq_id": list(seq_of.values()), "sequence": list(seq_of)})
    index = index.drop(columns="_w")

    for name, tbl in (("levels.csv.gz", levels),
                      ("embedding_index.csv.gz", index),
                      ("sequences.csv.gz", sequences.sort_values("seq_id"))):
        path = f"{args.out_dir}/{name}"
        tbl.to_csv(path, index=False, compression="gzip")
        print(f"wrote {path:38s} {len(tbl):9,} rows  {os.path.getsize(path)/1e6:6.1f} MB")
    print(f"\ndistinct sites to embed  : {len(index):,}")
    print(f"distinct windows (passes): {len(sequences):,}")
    print(f"embedding matrix         : {len(index)*1280*4/1e9:.2f} GB")


if __name__ == "__main__":
    main()
