#!/usr/bin/env python3
"""Turn Dukka's CD-HIT'd trimmed_versions files into the inputs for embedding + training.

INPUT  (from him, already CD-HIT'd, split and trimmed)
    {low,high}_{train,test}_{PXD,MSV7,MSV8,Merged}_trimmed.csv
    columns: UniProt, Position_New, Position_Old, sequences, Target

    Only Low and High are used. His fidelity table defines them as:
        Low  = Unfiltered positives + Unverified negatives   <- the conventional approach
        High = Filtered positives   + Verified & Filtered negatives
    where Filtered = verified + identified by >=2 PSMs + identified by >=2 search engines.
    (MediumLow and MediumHigh are the other two corners of that 2x2 and are not used here.)

OUTPUT (three small files, no sequence duplicated 200k times)
    levels.csv           one row per (dataset, level, split, site) with its label
    embedding_index.csv  one row per DISTINCT site: which window, and where in it
    sequences.csv        the 25k distinct windows to push through ESM-2

Nothing is rebuilt here. His files already carry the level definitions, the CD-HIT
clustering, the train/test split and the truncation. This script only verifies them,
reshapes them, and strips the duplicated sequence text.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

DATASETS = ("PXD", "MSV7", "MSV8", "Merged")
LEVELS = ("low", "high")
SPLITS = ("train", "test")
MAX_WINDOW = 1023          # ESM-2 limit the trimming was done against


def load_all(src):
    """Read the 16 Low/High files into one long table."""
    frames = []
    for dataset in DATASETS:
        for level in LEVELS:
            for split in SPLITS:
                path = f"{src}/{level}_{split}_{dataset}_trimmed.csv"
                if not os.path.exists(path):
                    sys.exit(f"missing input: {path}")
                d = pd.read_csv(path)
                expected = {"UniProt", "Position_New", "Position_Old", "sequences", "Target"}
                missing = expected - set(d.columns)
                if missing:
                    sys.exit(f"{path}: missing columns {missing}")
                d["dataset"], d["level"], d["split"] = dataset, level, split
                frames.append(d)
    return pd.concat(frames, ignore_index=True)


def verify(df):
    """Every check that must pass before these numbers are worth computing."""
    print("verifying ...")

    # 1. one row per site within a file -- a repeated site would be weighted twice
    dups = df.duplicated(["dataset", "level", "split", "UniProt", "Position_Old"]).sum()
    assert dups == 0, f"{dups:,} duplicated sites within a single file"
    print("  no duplicated sites inside any file")

    # 2. the window must actually be a window: at most MAX_WINDOW residues
    too_long = (df.sequences.str.len() > MAX_WINDOW).sum()
    assert too_long == 0, f"{too_long:,} windows longer than {MAX_WINDOW}"
    print(f"  every window is <= {MAX_WINDOW} residues")

    # 3. Position_New must land on a lysine inside its own window.
    #    This is the check that catches an off-by-one in the trimming.
    off = [(u, p) for u, p, s in zip(df.UniProt, df.Position_New, df.sequences)
           if not (1 <= p <= len(s) and s[p - 1] == "K")]
    assert not off, f"{len(off):,} rows where Position_New is not a K, e.g. {off[:3]}"
    print("  Position_New lands on a K in every row")

    # 4. a given site must get the SAME window everywhere it appears. If a site were
    #    trimmed differently in Low than in High, the two levels would be feeding the
    #    model different inputs and the comparison between them would be meaningless.
    per_site = df.groupby(["UniProt", "Position_Old"]).apply(
        lambda g: g.sequences.nunique() * 10 + g.Position_New.nunique(), include_groups=False)
    inconsistent = (per_site != 11).sum()
    assert inconsistent == 0, f"{inconsistent:,} sites given more than one window"
    print("  every site gets an identical window in every file it appears in")

    # 5. train and test must not share a protein, in ANY train-level/test-level pairing.
    #    The 2x2 matrix trains on one level and tests on the other, so it is not enough
    #    for each level to be internally clean.
    for dataset in df.dataset.unique():
        sub = df[df.dataset == dataset]
        for train_level in LEVELS:
            for test_level in LEVELS:
                tr = set(sub.UniProt[(sub.level == train_level) & (sub.split == "train")])
                te = set(sub.UniProt[(sub.level == test_level) & (sub.split == "test")])
                shared = tr & te
                assert not shared, (f"{dataset}: train {train_level} shares "
                                    f"{len(shared):,} proteins with test {test_level}")
    print("  no protein is shared between any train set and any test set")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.expanduser("~/Desktop/trimmed_versions"),
                    help="folder holding Dukka's *_trimmed.csv files")
    ap.add_argument("--out_dir", default="data_cdhit")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = load_all(args.src)
    print(f"loaded {len(df):,} rows from 16 files\n")
    verify(df)

    # ---- composition, for the record -------------------------------------------------
    print("\ncomposition:")
    summary = (df.groupby(["dataset", "level", "split"])
                 .agg(rows=("Target", "size"),
                      positive=("Target", lambda s: (s == "Positive").sum()),
                      negative=("Target", lambda s: (s == "Negative").sum()),
                      ambiguous=("Target", lambda s: (s == "Ambiguous").sum()),
                      proteins=("UniProt", "nunique"))
                 .reset_index())
    summary["neg_per_pos"] = (summary.negative / summary.positive).round(1)
    print(summary.to_string(index=False))

    # ---- one row per distinct site, with its window -----------------------------------
    # Verified above that a site's window never varies, so taking the first is safe.
    sites = df.drop_duplicates(["UniProt", "Position_Old"])[
        ["UniProt", "Position_Old", "Position_New", "sequences"]].reset_index(drop=True)

    # Give each distinct window an id, so 197k sites don't each carry ~955 characters.
    unique_sequences = pd.Index(sites.sequences.unique())
    seq_id = {s: i for i, s in enumerate(unique_sequences)}
    sites["seq_id"] = sites.sequences.map(seq_id)

    sequences = pd.DataFrame({"seq_id": range(len(unique_sequences)),
                              "sequence": unique_sequences})

    index = sites[["UniProt", "Position_Old", "Position_New", "seq_id"]]
    labels = df[["dataset", "level", "split", "UniProt", "Position_Old", "Target"]]

    # ---- write ------------------------------------------------------------------------
    paths = {
        "levels.csv.gz": labels,
        "embedding_index.csv.gz": index,
        "sequences.csv.gz": sequences,
    }
    print()
    for name, table in paths.items():
        path = f"{args.out_dir}/{name}"
        table.to_csv(path, index=False, compression="gzip")
        print(f"wrote {path:42s} {len(table):9,} rows  {os.path.getsize(path)/1e6:6.1f} MB")

    print(f"\ndistinct sites to embed  : {len(index):,}")
    print(f"distinct windows (passes): {len(sequences):,}")
    print(f"embedding matrix will be : {len(index) * 1280 * 4 / 1e9:.2f} GB")
    print("\nSites per window: every lysine sharing a window costs only one forward pass "
          f"({len(index)/len(sequences):.1f} sites per pass on average).")


if __name__ == "__main__":
    main()
