# How this analysis works, start to finish

Plain-English walkthrough of the acetylation level cross-testing, with a pointer to the code
behind each step. Written to be read top to bottom.

---

## 1. The question

Proteins get a chemical tag called an **acetyl group** attached to specific **lysine** residues
(the letter **K**). We want a model that looks at one lysine and says "tagged" or "not tagged".

Training needs both classes. Positives are easy — mass spectrometry reports lysines it saw
carrying the tag. **Negatives are the hard part**, and this project is about exactly that:

- **The usual approach.** Any lysine without an acetylation record is called negative. Cheap,
  but wrong in principle — "nobody looked" is not the same as "it isn't there".
- **Our approach.** Only count a lysine as negative when the experiment actually observed it
  *without* a tag. Far fewer negatives, but each is real evidence.

So the experiment is: **build a dataset each way, train on both, and see which gives the better
predictor.** The naive version is called **Low**, the verified version **High**.

---

## 2. The data

Three published proteomics datasets, kept separate throughout (Dr. Dukka was explicit that we do
not mix proteomes):

| Short name | Accession | In figures |
|---|---|---|
| PXD | PXD005793 | PXD57 |
| MSV7 | MSV000078509 | MSV78 |
| MSV8 | MSV000082644 | MSV82 |

Each one exists in two forms in `data/`:

- `unfiltered_{DS}.csv` — everything extracted from the raw experiment.
- `filtered_balanced_{DS}.csv` — the curated version, after de-duplication, a scan-count filter
  and the tryptic position balancing described in the Milestone 1 report.

Plus `data/human.fasta.gz`, the full sequence of every human protein, which is needed to find
where each lysine actually sits.

---

## 3. Building LOW — `scripts/build_low.py`

Low is the naive dataset. It is built **only** from the unfiltered file; it never touches the
curated one.

### Step 1 — keep the positives, throw away the negatives

In `build()`:

```python
pos = d[d.label == "Positive"].drop_duplicates(["protein_id", "protein_pos"])
```

Every verified negative is discarded. For PXD that is **7,669 rows deleted**, leaving **1,775
positive sites**.

Some lysines appear in the raw file as *both* Positive and Negative (287 in PXD, 591 in MSV7,
708 in MSV8). Because we keep only the positive rows, each of those silently becomes a Positive.
That is intentional and it means **Low can never contain a contradictory site**.

### Step 2 — invent new negatives

Walk every protein in that file, find every lysine, and if it is not one of the known positives,
call it a negative:

```python
for i, ch in enumerate(seq, 1):
    if ch != SITE_RESIDUE or (pid, i) in posset:
        continue
    pool.append((pid, i))
```

This produces an enormous pool — **154,203 for PXD, 232,076 for MSV7, 357,673 for MSV8**, roughly
40 to 100 invented negatives per positive.

The script asserts the two sets cannot overlap:

```python
assert not set(pool) & posset, "a created negative landed on a positive site"
```

### Step 3 — cut the negatives down to match the positives

Dr. Dukka specified **random undersampling** to an exact 1:1:

```python
rng = np.random.default_rng(draw)
pick = rng.choice(len(pool), size=min(len(pool), len(pos_rows)), replace=False)
```

So PXD's 154,203 invented negatives become 1,775, matching its 1,775 positives.

**There is deliberately no tryptic balancing in Low.** A random 1:1 cut would destroy it anyway,
which is the point Prakyat raised and the professor confirmed.

### Step 4 — do it three times

The sampling is random, so a fair question is whether the result depends on which negatives got
picked. The script draws **three independent samples** with seeds 0, 1 and 2. Positives are
identical across all three; negative overlap between draws is under 3%.

### Why there are tryptic flag columns anyway

Trypsin, the enzyme that chops proteins up before mass spectrometry, cuts after K or R but not
before P. So a lysine's position inside its peptide is partly an artefact of the chemistry, not
biology. The curated files track two flags for this: `K_first` (is the peptide's first residue a
K) and `K_second_last`.

Invented negatives were never observed, so they have no peptide. `peptide_flags()` reconstructs
the one they *would* have produced — treat the lysine as a missed cleavage, cut at the nearest
real tryptic sites either side, read the flags off that:

```python
i = bisect.bisect_left(cuts, pos)
start = cuts[i - 1] + 1 if i > 0 else 1
j = bisect.bisect_right(cuts, pos)
end = cuts[j] if j < len(cuts) else n
pep = seq[start - 1:end]
```

Checked against the recorded flags on real curated sites, this reproduces them **97.9% / 97.1%**
of the time on PXD, 95.6% / 90.8% on MSV7, 95.8% / 96.7% on MSV8. Nothing is balanced on these
columns — they exist only so we can later measure how much of the model's score is digestion
artefact.

**Output:** `outputs/{DS}_low_draw{0,1,2}.csv`

---

## 4. Building HIGH — `scripts/build_high.py`

High is the curated file used as it stands. Nothing is rebuilt and nothing is rebalanced — the
tryptic balancing already happened when those files were made.

The one thing that cannot be left alone is **contradictory sites**: lysines listed as both
Positive and Negative in the same curated file (160 in PXD, 387 in MSV7, 618 in MSV8). The same
residue produces one embedding, so it cannot carry two opposite labels. Two variants are built:

```python
if variant == "A":
    t["label"] = t.label.replace("Ambiguous", "Positive")
else:
    keep = (t.label != "Ambiguous").values
```

| | A: relabel as Positive | B: delete them |
|---|---|---|
| PXD | 1,323 / 4,928 | 1,163 / 4,928 |
| MSV7 | 2,213 / 10,872 | 1,826 / 10,872 |
| MSV8 | 8,535 / 11,242 | 7,917 / 11,242 |

Variant A recovers exactly the positive count in the original file, confirming those sites are
positives that also picked up negative evidence. A is also the like-for-like match to Low, since
Low resolves the same conflict the same way.

**Output:** `outputs/{DS}_high_{A,B}.csv`, same columns as Low so both load identically later.

---

## 5. Turning lysines into numbers — `scripts/extract_embeddings.py`

A neural network cannot read letters, so each lysine is converted into a list of **1,280 numbers**
describing that residue in the context of its protein. The converter is **ESM-2 650M**, a model
trained on millions of protein sequences. **We never train it** — it is frozen and used only to
produce numbers.

### Only embed each site once

The 15 level files hold 157,965 rows between them, but the three Low draws share all their
positives and Low overlaps heavily with High. Taking the union collapses this to **69,731 distinct
sites**:

```python
sites |= set(zip(d.UniProt, d.Position_Old))
```

### Handling proteins that are too long

ESM-2 can read about 1,023 residues at once; longer proteins must be cut. `trim_one()` is a port
of Dr. Dukka's `trim_seq`:

```python
if length <= window:              return seq, pos, "full"
if pos < window:                  return seq[:window], pos, "first"
if pos - 1 > length - window:     return seq[-window:], pos - (length - window), "last"
return seq[pos - 1 - half: pos + half], half + 1, "middle"
```

- protein fits → use it whole
- site near the start → take the first 1,023 residues
- site near the end → take the last 1,023
- site in the middle → take 1,023 centred on it

Two positions are tracked per site. **`Position_Old`** is where the lysine sits in the full
protein and is its identity. **`Position_New`** is where it sits inside the cut-down window and is
only used to read the vector out. They must not be confused: two middle sites of one protein both
get `Position_New = 512`, so everything downstream is keyed by `(UniProt, Position_Old)`.

### Sharing work between sites

Every lysine in a short protein lands in the same window, so one pass through the model serves all
of them. Only centred middle windows are unique to one site. That is why **69,731 sites cost only
13,848 forward passes**:

```python
windows.setdefault((pid, start), []).append((row_i, new_pos - 1))
```

### Reading out the vector

ESM-2 adds a marker token at each end of the sequence. Those are stripped before indexing:

```python
residues = hidden[j, 1:lengths[j] - 1]          # strip <cls> and <eos>
vecs = residues.float().cpu().numpy()
for row_i, within in members:
    emb[row_i] = vecs[within]
```

### Checks

Before any GPU time is spent, every site is verified — the window is genuinely a slice of its
protein, and both positions point at the same lysine:

```python
assert seq[start:start + len(win)] == win, f"{pid}:{pos} window is not a slice of the protein"
```

Afterwards the script reports the standard deviation of the output. It came out at **0.2805**,
matching the ~0.28 from two earlier independent runs in Colab — strong evidence the numbers are
right.

**Run:** `scripts/extract.sbatch` on an A100, 18 minutes.
**Output:** `outputs/embeddings.npy` (69,731 × 1,280) and `outputs/embeddings_index.csv`.

> **Note on versions.** `transformers` must stay on 4.x. In 5.x, ESM's rotary embedding routes
> through a Triton kernel that has to compile C code at runtime, which fails on RC because `gcc`
> is hidden behind the cluster's "blindfold" wrapper. The job file checks the version and exits
> with the fix rather than crashing mid-run.

---

## 6. Training and testing — `scripts/train_levels.py`

### The model

A small neural network on top of the frozen vectors. 1,280 inputs → 512 hidden units → 1 output:

```python
net = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.ReLU(), nn.Dropout(0.4),
                    nn.Linear(512, 1)).to(device)
```

Dropout 0.4 to limit overfitting, AdamW optimiser, `pos_weight` in the loss to handle uneven
classes, and early stopping when validation performance stops improving.

### Stopping the model from cheating

If the same protein appeared in both training and test, the model could memorise it. Every
protein in *any* level of a dataset is assigned to exactly one of 5 folds, once:

```python
proteins = np.array(sorted(set(high.UniProt).union(*[set(l.UniProt) for l in lows])))
np.random.default_rng(0).shuffle(proteins)
fold_of = {p: i % args.folds for i, p in enumerate(proteins)}
```

A cell then trains on the training level's sites *outside* fold k and tests on the testing
level's sites *inside* fold k. This is asserted rather than assumed:

```python
assert not (set(tr_t.UniProt[tr_m | va_m]) & set(te_t.UniProt[te_m])), \
    "protein leaked between train and test"
```

A further 10% of training proteins are held out as a validation set, used for early stopping and
for choosing the decision threshold — never the test fold.

### The four cells

For each dataset and each High variant, four combinations are run:

| | tested on Low | tested on High |
|---|---|---|
| **trained on Low** | Low→Low | Low→High |
| **trained on High** | High→Low | High→High |

### The three runs

Run *i* uses **Low draw i, fold i and seed i**, so the spread across runs reflects three things
together: which negatives were randomly drawn, which proteins were held out, and how the network
was initialised.

### The honesty check

Alongside the real model, every cell also fits a logistic regression on **nothing but the two
tryptic flags**:

```python
FL = ["k_first", "k_second_last"]
lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Ftr, ytr)
```

Low has no positional balancing, so this measures how much of the score is digestion artefact
rather than acetylation.

**Run:** `scripts/train.sbatch`.
**Output:** `outputs/level_matrix_results.csv`.

---

## 7. The figures — `scripts/plot_matrix.py`

Draws the 2×2 grids in Dr. Dukka's layout: Low first on both axes, red cell borders, value over
±std, "Training data" / "Testing data". Writes one figure per dataset plus a combined
three-panel version, for each metric and each High variant.

`viridis_r` is used so low scores are bright yellow and high scores dark, matching the colouring
in his original figure.

---

## 8. What came out

### The main result

Read down the **right-hand column** of any figure — both cells face the same honest test set, so
the only difference is what the model was trained on. AUROC, High variant B:

| | trained on High | trained on Low | advantage |
|---|---|---|---|
| PXD57 | **0.939** | 0.792 | **+0.147** |
| MSV78 | **0.793** | 0.730 | **+0.063** |
| MSV82 | **0.906** | 0.820 | **+0.086** |

Verified negatives produce a better predictor in all three datasets. That is the claim the
project set out to test.

### Variant B beats variant A everywhere

High→High AUROC: 0.939 vs 0.923, 0.793 vs 0.781, 0.906 vs 0.894. Deleting contradictory sites is
better than relabelling them.

### An independent check passed

PXD's High→High reached 0.923–0.939 AUROC. The earlier Colab cross-validation on the same data
gave **0.93** — a different machine, a different transformers version, rebuilt windowing code and
a new fold assignment, arriving at the same answer.

### Low behaves consistently

Low→Low is 0.812 / 0.818 / 0.821 across the three proteomes. Low acts as a controlled condition,
which is what makes the variation in High→High (0.939 / 0.793 / 0.906) readable as a real quality
difference between the curated datasets.

---

## 9. Caveats to carry into the writeup

**MCC and AUROC disagree for MSV78.** By MCC, its High→High (0.339) falls *below* its Low→Low
(0.492), which would imply invented negatives beat real ones. AUROC puts High→High back on top at
0.793. The cause is class balance — MSV78's High test set is only 15–18% positive and MCC
collapses under imbalance. Report both metrics, lead with AUROC.

**Part of the Low→Low cell is tryptic artefact.** The two-flag baseline alone reaches AUROC
0.569–0.658 there, which is 21% to 51% of the above-chance signal. It does not touch the
right-hand column where the main claim sits, but it should be disclosed.

**Testing on Low is uninformative about model quality.** The left column is poor everywhere
because the test labels are partly wrong by construction, not because the models are bad.

**Protein-level splitting, not similarity-level.** Proteins never cross between train and test,
but homologous proteins can still sit on both sides. A sequence-identity-based split (for example
at 30%) would be a stronger control and has not been done.

**Sites missing from the FASTA were dropped.** A small number of proteins in the source files are
absent from `human.fasta.gz` and those sites are excluded. The drop is reported by each script
when it happens.

---

## 10. Running the whole thing

```bash
git clone https://github.com/Prakyatp/capstone.git ~/ptm-levels && cd ~/ptm-levels
conda activate ptm
mkdir -p outputs logs

python scripts/build_low.py          # seconds, CPU
python scripts/build_high.py         # seconds, CPU
sbatch scripts/extract.sbatch        # ~18 min on an A100
sbatch scripts/train.sbatch          # minutes
python scripts/plot_matrix.py        # figures + text summary
```
