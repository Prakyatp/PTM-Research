# testing/ — the class-ratio experiment

**Not the real results.** This folder is a diagnostic, kept apart from `data_cdhit/` so the
two never get confused.

## The question it answers

The earlier, pre-CD-HIT run forced Low to exactly 1:1 by random undersampling. Dukka's data
leaves Low at 19–35 negatives per positive. Between the two runs:

| low→low | MCC | AUROC |
|---|---|---|
| old (1:1) | 0.457 | 0.812 |
| new (19–35:1) | 0.164 | 0.764 |
| change | **−64%** | **−5%** |

MCC collapsed while AUROC barely moved. That is what a class-ratio effect looks like — AUROC is
immune to imbalance and MCC is not. If CD-HIT had removed something the model was exploiting,
both would have fallen.

This folder tests that directly: **same proteins, same CD-HIT clustering, same train/test splits —
only the ratio changes.**

## What's here

`levels_balanced.csv.gz` — every train and test set undersampled to exactly 1:1, for all four
datasets, in three independent draws. 231,840 rows.

| dataset | level | split | original | balanced |
|---|---|---|---|---|
| PXD | low | train | 1,082p / 38,273n | 1,082 / 1,082 |
| PXD | low | test | 334p / 10,799n | 334 / 334 |
| PXD | high | train | 1,023p / 5,294n | 1,023 / 1,023 |
| PXD | high | test | 318p / 1,317n | 318 / 318 |
| MSV7 | high | train | 1,339p / 8,917n | 1,339 / 1,339 |
| MSV8 | high | train | 6,613p / 9,635n | 6,613 / 6,613 |
| Merged | high | train | 6,539p / 13,782n | 6,539 / 6,539 |

Three draws, differently seeded, so each run uses its own sample and the error bars cover which
negatives were kept. Train and test use different seeds so a draw never pairs the same arbitrary
sample on both sides.

**No new embeddings needed.** These sites are a subset of what is already in
`data_cdhit/embeddings.npy`, so training reads the same matrix.

## Running it

```bash
python scripts/make_balanced_testing.py           # regenerate the tables
python scripts/train_cdhit.py \
    --levels testing/levels_balanced.csv.gz \
    --out    testing/results_balanced.csv
```

`train_cdhit.py` detects the `draw` column and gives run *i* draw *i*.

## Reading the result

**If the ratio is the whole story**, `low→low` MCC should climb from 0.164 back toward the ~0.457
of the earlier run, and all four cells become directly comparable on MCC for the first time,
since every test set is now 50% positive.

**If it doesn't recover**, something besides the ratio is involved and we look further.

**Watch `high→high` too.** It is currently 0.679 MCC at 19% positive; balanced to 50% it should
rise, because MCC rewards balance. If it doesn't, that is informative in itself.

## Caveats

The balanced test sets are **much smaller** — PXD high test drops from 1,635 sites to 636 — so
expect wider error bars than the main run.

Undersampling throws away real data, including up to 97% of Low's negatives. This is a
diagnostic to explain a discrepancy, **not a result to report**. The numbers in `data_cdhit/`
remain the ones of record.

Verified on generation: every group exactly 1:1, no duplicate sites, and no protein shared
between any train and any test set in any draw.
