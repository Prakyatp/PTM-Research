# Pipeline on Dr. Dukka's CD-HIT'd data

What was done, the code behind each step, and what each step produced.

---

## What changed, and why

Earlier we built Low and High ourselves from the raw files. Dr. Dukka has now returned his own
version: CD-HIT clustered, train/test split, and already truncated. **His files supersede ours**,
because the CD-HIT clustering is the one methodological gap our version had — our split was by
protein identity, which stops the same protein crossing between train and test but does nothing
about near-identical paralogues.

Three differences worth knowing before reading the numbers:

| | our earlier build | his files |
|---|---|---|
| Low's class ratio | forced to exactly 1:1 | left at **19–35 negatives per positive** |
| contradictory sites | resolved two ways (A / B) | kept as a third label, `Ambiguous` |
| train/test split | 5-fold CV we made, grouped by protein | **his**, fixed, grouped by CD-HIT cluster |

His Low is *not* randomly undersampled to 1:1. That was the instruction from the October WhatsApp
exchange, but these CSVs are dated 23 June, so they predate it. We are following the files.

### The fidelity levels

From his slide:

| Level | Positives | Negatives | |
|---|---|---|---|
| **Low** | Unfiltered | Unverified | ← the conventional approach |
| MediumLow | Filtered | Unverified | *not used* |
| MediumHigh | Unfiltered | Verified | *not used* |
| **High** | Filtered | Verified & Filtered | |

where **Filtered** = verified + identified by ≥2 PSMs + identified by ≥2 search engines.

Only Low and High are used here. They are the two corners of that 2×2 that differ in *both*
dimensions, which is what makes "conventional vs careful" a single clean comparison.

---

## Step 1 — read and verify his files

`scripts/prepare_cdhit_levels.py`, functions `load_all()` and `verify()`

Reads the 16 relevant files (`{low,high}_{train,test}_{PXD,MSV7,MSV8,Merged}_trimmed.csv`) into one
long table, then runs five checks. Nothing is rebuilt — the script only confirms his data is sound
and reshapes it.

**Result: 527,695 rows loaded, all five checks passed.**

```
  no duplicated sites inside any file
  every window is <= 1023 residues
  Position_New lands on a K in every row
  every site gets an identical window in every file it appears in
  no protein is shared between any train set and any test set
```

Two of those are worth explaining.

**"every site gets an identical window"** — a site appears in several files (Low and High, train
and test across datasets). If it had been trimmed differently in Low than in High, the two levels
would be feeding the model different *inputs*, and any difference between them would be
meaningless. Checked across all 197,483 distinct sites: zero conflicts.

```python
per_site = df.groupby(["UniProt", "Position_Old"]).apply(
    lambda g: g.sequences.nunique() * 10 + g.Position_New.nunique(), include_groups=False)
inconsistent = (per_site != 11).sum()
```

**"no protein shared between any train and any test set"** — the 2×2 matrix trains on one level
and tests on the *other*, so it is not enough for each level to be internally clean. All 16
train-level × test-level combinations across the four datasets were checked, and every one has
**zero** shared proteins. This is the CD-HIT work doing its job.

---

## Step 2 — the composition that came out

| dataset | level | split | rows | positive | negative | ambiguous | proteins | neg per pos |
|---|---|---|---|---|---|---|---|---|
| PXD | low | train | 39,553 | 1,082 | 38,273 | 198 | 758 | 35.4 |
| PXD | low | test | 11,198 | 334 | 10,799 | 65 | 215 | 32.3 |
| PXD | high | train | 6,505 | 1,023 | 5,294 | 188 | 2,455 | 5.2 |
| PXD | high | test | 1,695 | 318 | 1,317 | 60 | 617 | 4.1 |
| MSV7 | low | train | 41,345 | 1,187 | 39,708 | 450 | 839 | 33.5 |
| MSV7 | low | test | 10,497 | 343 | 10,048 | 106 | 225 | 29.3 |
| MSV7 | high | train | 10,554 | 1,339 | 8,917 | 298 | 3,113 | 6.7 |
| MSV7 | high | test | 2,506 | 380 | 2,057 | 69 | 780 | 5.4 |
| MSV8 | low | train | 134,143 | 6,615 | 127,001 | 527 | 2,622 | 19.2 |
| MSV8 | low | test | 37,248 | 1,773 | 35,336 | 139 | 667 | 19.9 |
| MSV8 | high | train | 16,774 | 6,613 | 9,635 | 526 | 5,684 | 1.5 |
| MSV8 | high | test | 4,212 | 1,773 | 2,300 | 139 | 1,422 | 1.3 |
| Merged | low | train | 145,778 | 5,990 | 137,509 | 2,279 | 2,840 | 23.0 |
| Merged | low | test | 38,741 | 1,580 | 36,524 | 637 | 729 | 23.1 |
| Merged | high | train | 21,423 | 6,539 | 13,782 | 1,102 | 6,179 | 2.1 |
| Merged | high | test | 5,523 | 1,751 | 3,475 | 297 | 1,575 | 2.0 |

**Two patterns to notice.**

Low has **far more rows but far fewer proteins** — PXD Low train is 39,553 sites across 758
proteins (52 per protein), against High's 6,505 across 2,455 (2.7 per protein). That is exactly
what "label every other lysine negative" produces: a few proteins, exhaustively covered.

**The class ratio differs enormously between levels** — Low runs 19–35:1, High runs 1.3–6.7:1.
This is why AUROC is the number to compare across cells. MCC is reported as well but is strongly
affected by class balance, which is what produced the misleading MSV7 result in the earlier
analysis.

---

## Step 3 — strip the duplicated sequence text

`scripts/prepare_cdhit_levels.py`, the section after `verify()`

His files repeat the full ~955-character window on every row, so the same sequence appears
hundreds of times. Since a site's window never varies (verified in step 1), each distinct window
gets an id and is stored once:

```python
sites = df.drop_duplicates(["UniProt", "Position_Old"])[...]
unique_sequences = pd.Index(sites.sequences.unique())
sites["seq_id"] = sites.sequences.map({s: i for i, s in enumerate(unique_sequences)})
```

**Result: three small files, 6.6 MB in total, from 422 MB of input.**

| file | rows | size | what it holds |
|---|---|---|---|
| `data_cdhit/levels.csv.gz` | 527,695 | 1.7 MB | dataset, level, split, site, label |
| `data_cdhit/embedding_index.csv.gz` | 197,483 | 0.9 MB | each distinct site → which window, which residue |
| `data_cdhit/sequences.csv.gz` | 25,413 | 4.1 MB | the distinct windows to push through ESM-2 |

Small enough to live in git, so the whole thing clones onto RC.

---

## Step 4 — embeddings (GPU)

`scripts/extract_cdhit.py`

Much simpler than the earlier version, because his files are already trimmed: no FASTA to read, no
truncation to compute. We push the 25,413 distinct windows through frozen ESM-2 650M and read the
residue each site points at.

Sites sharing a window cost **one** forward pass between them — **7.8 sites per pass on average**,
which is why 197,483 sites need only 25,413 passes.

The marker tokens ESM-2 adds at each end are stripped before indexing, so index 0 is the first real
residue:

```python
residues = hidden[j, 1:lengths[j] - 1]          # strip <cls> and <eos>
vectors = residues.float().cpu().numpy()
for row_i, within in mem:
    emb[row_i] = vectors[within]
```

**Expected output:** `data_cdhit/embeddings.npy`, 197,483 × 1,280 float32, **1.01 GB**, about
35 minutes on an A100. Row *i* corresponds to row *i* of `embedding_index.csv.gz`.

It checkpoints every 1,000 windows, so a walltime kill costs only the batch in flight.

**The number to check when it finishes:** the reported standard deviation should land near **0.28**.
Every previous ESM-2 run in this project — two in Colab, one on RC — gave ~0.28, so a different
value means something in the stack changed the vectors.

---

## Step 5 — training and the 2×2 matrix

`scripts/train_cdhit.py`

For each dataset, four cells: train on Low or High, test on Low or High. The model is the same
small network as before — 1,280 → 512 → 1, dropout 0.4, AdamW, `pos_weight` for the class
imbalance, early stopping on validation AUPRC.

**One real difference from the earlier run.** His split is fixed, so there are no cross-validation
folds to vary. The runs differ only in the network's random initialisation, which means the error
bars here are narrower in meaning than the earlier ones — they capture initialisation variance
only, not which proteins happened to be held out.

A tenth of the *training* proteins are held out for early stopping and threshold selection,
grouped by protein so none is split:

```python
train_proteins = np.array(sorted(set(tr_all.UniProt)))
val_proteins = set(rng.choice(train_proteins, size=n_val, replace=False))
```

and the no-leakage condition is asserted per cell rather than assumed:

```python
assert not (set(tr.UniProt) | set(va.UniProt)) & set(te.UniProt), \
    "protein leaked between train and test"
```

**The `Ambiguous` label.** His files carry a third class — 188 to 2,279 rows per file. `--ambiguous`
decides what happens to it, and whichever is chosen applies to training **and** test, so a cell is
never scored against labels the model was not trained to produce:

- `drop` (default) — excluded entirely, leaving 520,615 of 527,695 rows
- `positive` — treated as Positive, keeping all 527,695

The sbatch runs both.

**Split sizes per cell** (after dropping Ambiguous, 10% validation):

| dataset | cell | fit | validation | test |
|---|---|---|---|---|
| PXD | low→low | 35,813 | 3,542 | 11,133 |
| PXD | low→high | 35,813 | 3,542 | 1,635 |
| PXD | high→low | 5,729 | 588 | 11,133 |
| PXD | high→high | 5,729 | 588 | 1,635 |
| MSV7 | high→high | 9,278 | 978 | 2,437 |
| MSV8 | high→high | 14,655 | 1,593 | 4,073 |

All verified: zero protein leakage, every site present in the embedding index, every validation
set containing both classes.

---

## How to run it on RC

```bash
cd ~/ptm-levels && git pull
conda activate ptm
mkdir -p logs
sbatch scripts/cdhit.sbatch
tail -f logs/ptm-cdhit-*.out
```

That one job does embeddings, then training with `--ambiguous drop`, then training with
`--ambiguous positive`. Roughly 45 minutes end to end.

To regenerate the three data files from his originals instead of using the committed ones:

```bash
python scripts/prepare_cdhit_levels.py --src /path/to/trimmed_versions
```

`Merged` is excluded from training by default, since Dr. Dukka asked for each proteome
individually. Add it with `--datasets PXD MSV7 MSV8 Merged`.

---

## What to read, and what to be careful about

**Read down the right-hand column** of each matrix — the `→ High` cells. Both are scored on the
same verified test set, so the only difference between them is what the model was trained on. That
gap is the cost of the conventional approach.

**AUROC, not MCC, for comparing cells.** Low's test sets are 19–35:1 and High's are 1.3–6.7:1. MCC
drops sharply under imbalance, which in the earlier analysis made MSV7's High→High look
catastrophically bad (0.334) when AUROC put it at a perfectly reasonable 0.793.

**The left-hand column is not a measure of model quality.** Testing on Low means scoring against
labels that are partly wrong by construction — the "negatives" are unverified assumptions.

**The error bars are narrower in meaning than before.** With a fixed split, three runs capture only
initialisation variance. They say nothing about how much the result would move under a different
train/test division.

**Still not done:** a shuffled-label control. We have never confirmed the pipeline returns ~0.5
AUROC when the labels are randomised. It is the standard check for leakage of kinds nobody
anticipated, it costs minutes, and it would be worth running before these numbers go anywhere.
