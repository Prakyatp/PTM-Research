#!/usr/bin/env python3
"""Verify the no-leakage property Dukka asked about.

    "in my design i make sure there is no leakage while doing cross testing,
     meaning no high train proteins are present in low test proteins and no
     low train proteins are present in high test proteins.
     You can check this property on your pipeline."     -- 2026-10-18

Checks all four train-level x test-level combinations per dataset, at both the protein
level and the site level, and prints a table you can paste straight into a message.
"""
import argparse
import itertools

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default="data_cdhit/levels.csv.gz")
    args = ap.parse_args()

    labels = pd.read_csv(args.levels)
    datasets = [d for d in ("PXD", "MSV7", "MSV8", "Merged") if d in set(labels.dataset)]

    print("No-leakage check: no training protein may appear in any test set,")
    print("including when training on one fidelity level and testing on the other.\n")
    print(f"{'dataset':8s} {'train':5s}    {'test':5s} {'train prot':>11s} {'test prot':>10s} "
          f"{'shared prot':>12s} {'shared sites':>13s}  verdict")

    all_clean = True
    for dataset in datasets:
        sub = labels[labels.dataset == dataset]
        for train_level, test_level in itertools.product(("low", "high"), repeat=2):
            tr = sub[(sub.level == train_level) & (sub.split == "train")]
            te = sub[(sub.level == test_level) & (sub.split == "test")]

            shared_proteins = set(tr.UniProt) & set(te.UniProt)
            shared_sites = (set(zip(tr.UniProt, tr.Position_Old))
                            & set(zip(te.UniProt, te.Position_Old)))

            clean = not shared_proteins and not shared_sites
            all_clean &= clean
            print(f"{dataset:8s} {train_level:5s} -> {test_level:5s} "
                  f"{tr.UniProt.nunique():11,} {te.UniProt.nunique():10,} "
                  f"{len(shared_proteins):12,} {len(shared_sites):13,}  "
                  f"{'CLEAN' if clean else '*** LEAK ***'}")
        print()

    print(f"all combinations clean: {all_clean}")
    if not all_clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
