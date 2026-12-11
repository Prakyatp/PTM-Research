# Milestone 3 — Multimodal Extension with ESM3

## 1. Motivation and research question

Milestone 2 established the project's central empirical finding: on identical
proteins and identical CD-HIT 0.7 splits, training a frozen-encoder predictor
on experimentally verified negatives rather than conventionally invented
negatives raised held-out AUROC by +0.063 to +0.147 across the three
mass-spectrometry datasets. That result was produced with the frozen
sequence-only encoder **ESM-2 650M** feeding a 2-layer MLP.

The open question Milestone 3 addresses is whether **adding three-dimensional
structural information** to the protein language model's input can further
improve acetylation-site prediction. Lysine acetylation is a chemically local
modification whose accessibility is governed by sidechain orientation, solvent
exposure, and local backbone geometry — none of which are directly recoverable
from the amino-acid sequence alone. If a frozen multimodal encoder can supply
these cues to the downstream MLP for free, performance should improve;
alternatively, if sequence context already saturates the signal available at
the level of frozen embeddings, structure may add nothing or may even hurt by
displacing useful sequence information. Either outcome is informative.

The multimodal foundation model chosen for this experiment is **ESM3**,
released by EvolutionaryScale in 2024 (Hayes et al.). ESM3 is a transformer
that accepts up to six parallel input tracks per residue — sequence, 3D
structure, secondary structure, solvent-accessible surface area, protein-level
function annotations, and residue-level annotations — and fuses them into a
single 1536-dimensional per-residue representation. The small open-weights
checkpoint (`esm3_sm_open_v1`, 1.4B parameters) is used throughout this
milestone. The experimental design is a four-way ablation that holds every
downstream training detail constant across cells, so that any difference in
performance is attributable to the encoder and the active input modalities.

## 2. The ESM3 model

### 2.1 Architecture summary

ESM3 is a masked multimodal language model built on a bidirectional
transformer backbone. Each of its six input tracks has its own tokenizer that
converts raw input into discrete token IDs; the tokens from each track are
embedded, summed position-wise, and processed by the transformer stack. At
output, shallow per-track prediction heads project the final representations
back into token probabilities for each modality, allowing ESM3 to generate or
denoise any track from any subset of the others.

For the purposes of this project only two tracks are used:

1. **Sequence track.** 33-token vocabulary (20 amino acids, ambiguity codes,
   special tokens). Input is a plain string; the tokenizer produces one
   integer per residue, plus boundary tokens (`<bos>`, `<eos>`).
2. **Structure track.** 4,096-token vocabulary learned by a VQ-VAE.
   Input is an **atom37** coordinate tensor of shape `(L, 37, 3)` — 37 slots
   per residue representing N, CA, C, CB, O, and every sidechain atom of the
   20 amino acids. The VQ-VAE encodes each residue's local 3D neighborhood as
   a discrete token from the learned codebook.

Other tracks (secondary structure, SASA, function, residue annotations) are
left empty throughout this milestone. The function track in particular was
deliberately excluded to avoid any possibility of label leakage: acetylation
is itself a residue-level annotation in UniProt, and feeding ESM3 function
features near known modification sites could reveal the label through the
back door.

### 2.2 Public API and input control

ESM3 exposes two API levels. The higher-level `ESMProtein` dataclass bundles
raw inputs (sequence string, atom37 coordinates, and optional other tracks)
into a single object; `model.encode(protein)` runs each track's tokenizer and
returns parallel token tensors. The lower-level `model.forward(...)` accepts
these token tensors as keyword arguments — `sequence_tokens`,
`structure_tokens`, `ss8_tokens`, `sasa_tokens`, `function_tokens`,
`residue_annotation_tokens`. Any track not passed is filled with the model's
internal `<pad>` token and contributes essentially zero to the fused output.

Critically, ESM3 does **not** expose a `mode = seq | struct | both` flag.
Which modalities contribute is controlled entirely by what the user chooses
to pass. This design — a direct consequence of the masked-multimodal
pretraining objective — is what makes principled ablation possible at
inference time.

## 3. Data pipeline

### 3.1 Reuse of the Milestone 2 split

To ensure a controlled comparison with the ESM-2 baseline from Milestone 2,
no new data preparation is introduced. The train/test split used for every
Milestone 3 training run is the same **CD-HIT 0.7** protein-level split used
in Milestone 2, stored in `data_cdhit/levels.csv.gz` with per-site train/test
assignment. The validation-split RNG seed is also matched exactly to
Milestone 2's (`run`, not `1000 + run`), so the proteins carved out for early
stopping are byte-identical across the two experiments.

The downstream model, loss, optimizer, dropout, pos_weight, batch size, early
stopping criterion, threshold-selection rule, number of seeds, and ambiguous
handling are all preserved verbatim from Milestone 2. The only variables
across the four cells of the ablation matrix are (a) which encoder produces
the embeddings and (b) which input tracks that encoder sees.

### 3.2 Structural data — AlphaFold Database

Experimentally resolved protein structures from the Protein Data Bank cover
only a fraction of the human proteome and are heavily biased toward
well-studied families. To obtain uniform coverage across our 8,564-protein
High dataset, we rely on **predicted structures from the AlphaFold Database**
(Jumper et al., 2021; Varadi et al., 2022). The database provides one
predicted structure per UniProt protein, with per-residue confidence
(pLDDT) scores attached to every CA atom.

The structural data pipeline consists of three steps:

1. **Fetch.** `scripts/fetch_alphafold.py` queries the EBI AlphaFold API for
   each UniProt accession in the High dataset and downloads the current PDB
   file. 8,471 of 8,564 proteins (99.0%) had an available AlphaFold model.
   Proteins without a model (93 in total, primarily very long or recently
   added UniProt entries) are dropped from any mode that requires structure.

2. **Verify.** `scripts/parse_pdb_backbone.py` cross-verifies each PDB's
   SEQRES record against our UniProt FASTA residue by residue. Length must
   match, and every three-letter residue code must translate to the exact
   one-letter residue in the FASTA. The ATOM block is then checked for the
   same correspondence. A single disagreement at any residue drops the whole
   protein, because a downstream windowing operation would otherwise place
   acetylation site labels at wrong 3D coordinates. 8,389 of 8,471 proteins
   (99.0%) pass verification; the 82 that fail are mostly isoform mismatches
   where the AlphaFold entry targets a different canonical isoform than our
   FASTA.

3. **Extract.** For every surviving protein, the N, CA, and C backbone atom
   coordinates of each residue are extracted, together with the pLDDT score.
   The result is a compressed CSV (`structure/alphafold_backbone.csv.gz`,
   177 MB) holding 5.6 million residue-level records across the 8,389
   verified proteins, with mean pLDDT 70.5.

### 3.3 Discovery of the three-atom requirement

The first iteration of the Milestone 3 pipeline extracted only α-carbon (CA)
coordinates — one atom per residue — and populated only slot 1 of ESM3's
atom37 tensor, leaving the remaining 36 slots as `NaN`. Initial results were
discouraging: ESM3-both performance was consistently slightly worse than the
ESM-2 baseline, with high seed variance.

Inspection of ESM3's structure VQ-VAE source code revealed the cause. In
`esm/models/vqvae.py`, the `StructureTokenEncoder.encode()` method explicitly
asserts the input shape:

```python
# line 298
coords = coords[..., :3, :]
# line 213
assert coords.size(-1) == 3 and coords.size(-2) == 3, "need N, CA, C"
# line 299
affine, affine_mask = build_affine3d_from_coordinates(coords=coords)
# line 317
z = z.masked_fill(~affine_mask.unsqueeze(2), 0)
```

The encoder takes exactly **three backbone atoms per residue** — nitrogen
(N), α-carbon (CA), and carbonyl carbon (C) — and uses them to construct a
per-residue local coordinate frame. The frame is defined by CA as the origin,
the N→CA direction as one axis, and the C→CA direction as a second, with the
perpendicular cross product as the third. Three non-collinear points are the
minimum geometric requirement to define a plane in 3D, so any residue missing
even one of these three atoms produces an undefined frame.

With CA-only input, the N and C slots were `NaN`, `build_affine3d_from_coordinates`
could not construct a frame for any residue, and `affine_mask` was `False`
everywhere. Line 317 then zeroed the structure encoder's output for every
residue — the structure track was effectively silent despite being nominally
provided. The initial run was therefore not a test of multimodality but
a slight, slightly-degraded reconstruction of the ESM-2 run with a larger
sequence-only encoder.

Correcting this required re-parsing every AlphaFold PDB to extract the full
N, CA, and C backbone atoms per residue, which is what the pipeline described
in Section 3.2 now does. Any residue missing even one of the three backbone
atoms drops the whole protein (82 additional drops beyond the sequence-
verification step, final count 8,389).

## 4. Ablation design

### 4.1 The four cells

| Cell | Encoder | Sequence track | Structure track |
|---|---|---|---|
| **ESM-2 (M2 baseline)** | ESM-2 650M | real amino acids | — (not supported by the encoder) |
| **ESM3-seq** | ESM3 1.4B | real amino acids | nothing passed |
| **ESM3-struct** | ESM3 1.4B | all `<mask>` tokens | real N/CA/C |
| **ESM3-both** | ESM3 1.4B | real amino acids | real N/CA/C |

The ESM-2 cell is the published Milestone 2 result, carried over for
comparison. The three ESM3 cells differ only in which tracks are populated
at inference time; the encoder weights, the downstream MLP, the splits, the
seeds, and every other knob are held identical.

### 4.2 Implementing the three ESM3 cells

The implementation is in `scripts/extract_esm3.py`, which takes a `--mode`
argument.

**`seq`.** The `ESMProtein` object is constructed with only a sequence string.
No `coordinates` argument is supplied, so `model.encode()` emits only
sequence tokens. `model.forward()` is called with `sequence_tokens` only;
structure contributes `<pad>` and is effectively absent.

**`struct`.** The `ESMProtein` is constructed with both sequence and
coordinates. After `model.encode()`, the returned sequence-token tensor is
overwritten with ESM3's sequence-mask token ID at every real residue
position, keeping only the `<bos>` and `<eos>` boundary markers so position
accounting remains valid. The structure tokens pass through untouched.
`model.forward()` thus receives real structure tokens and sequence tokens
devoid of amino-acid identity.

**`both`.** Both tracks pass through untouched. This is the full multimodal
configuration.

In all three modes the sequence window is truncated to ESM3's native 2048
residues using the same four-case truncation rule from Milestone 2 (full /
first / last / middle), applied in parallel to the sequence string and the
coordinate tensor so the two streams remain index-aligned. For proteins
shorter than 2048 residues (the median human protein is ≈400 residues; ≈85%
of proteins), the entire protein fits in the window.

### 4.3 Downstream classifier

For all four cells, the downstream classifier is a 2-layer MLP operating on
the frozen per-residue embedding at the labelled lysine. The architecture is
`Linear(d → 512) → ReLU → Dropout(0.4) → Linear(512 → 1)`, where `d` equals
1280 for the ESM-2 cell and 1536 for the three ESM3 cells (a shape
requirement forced by the encoders, not a design choice). Features are
standard-scaled on the training set before entering the MLP. Loss is
`BCEWithLogitsLoss` with a positive-class weight equal to the train-set
negative/positive ratio. Optimization is AdamW at `lr=1e-3`, `weight_decay=1e-2`,
`batch_size=1024`, for up to 100 epochs with early stopping on validation
AUPRC (patience 10). The operating threshold is chosen to maximize MCC on the
validation set, searched over 97 evenly-spaced values in [0.02, 0.98]. Each
cell is run with 3 seeds that vary only the MLP initialization and the
validation-protein carving.

## 5. Results

### 5.1 MCC — High→High, mean ± std over 3 seeds

| Dataset | ESM-2 (M2) | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| **PXD** | **0.679** | 0.652 ± 0.004 | 0.287 ± 0.042 | 0.627 ± 0.030 |
| **MSV7** | **0.361** | 0.361 ± 0.017 | 0.234 ± 0.060 | 0.321 ± 0.005 |
| **MSV8** | **0.661** | 0.638 ± 0.021 | 0.535 ± 0.002 | 0.596 ± 0.017 |

### 5.2 AUROC — High→High, mean ± std over 3 seeds

| Dataset | ESM-2 (M2) | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| **PXD** | **0.931** | 0.928 ± 0.003 | 0.734 ± 0.008 | 0.913 ± 0.003 |
| **MSV7** | 0.818 | 0.798 ± 0.009 | 0.719 ± 0.025 | 0.786 ± 0.008 |
| **MSV8** | **0.912** | 0.906 ± 0.003 | 0.837 ± 0.001 | 0.892 ± 0.002 |

### 5.3 Per-seed detail

**ESM3-seq.**  PXD: 0.650, 0.657, 0.650 · MSV7: 0.367, 0.342, 0.374 · MSV8: 0.637, 0.659, 0.617

**ESM3-struct.** PXD: 0.334, 0.251, 0.277 · MSV7: 0.166, 0.261, 0.277 · MSV8: 0.537, 0.535, 0.533

**ESM3-both.** PXD: 0.653, 0.635, 0.593 · MSV7: 0.326, 0.319, 0.316 · MSV8: 0.576, 0.603, 0.608

Full results CSVs: `outputs_esm3/results_cdhit_high_{seq,struct,both}.csv`.

### 5.4 Coverage

Because `seq` mode retains proteins without AlphaFold models while `struct`
and `both` modes drop them, the test sets differ slightly across modes:

| Dataset | CD-HIT sites | seq | struct | both |
|---|---|---|---|---|
| PXD | 7,952 | 6,244 (78.5%) | 5,949 (74.8%) | 5,949 (74.8%) |
| MSV7 | 12,693 | 12,402 (97.7%) | 11,941 (94.1%) | 11,941 (94.1%) |
| MSV8 | 20,321 | 18,817 (92.6%) | 17,705 (87.1%) | 17,705 (87.1%) |

The PXD coverage is lower than the dataset-level drop would suggest because
Milestone 2's High-B labels (`outputs/PXD_high_B.csv`) differ slightly from
Dr. Dukka's CD-HIT'd data (`data_cdhit/levels.csv.gz`) in the sites they
include. The ESM3 embeddings were keyed on Milestone 2's High-B labels, so
sites that are in CD-HIT but not in High-B are absent from the embedding
store.

## 6. Findings

### 6.1 Structure alone contains real signal

ESM3-struct achieves MCC 0.287 (PXD), 0.234 (MSV7), 0.535 (MSV8) — all
substantially above chance. Structure alone, with the amino acid sequence
completely masked out, can discriminate acetylation sites. This result would
not have been measurable from the initial CA-only run, where the structure
encoder was zeroed out internally; the N/CA/C fix is what made it visible.
The MSV8 figure in particular (MCC 0.535) is only 0.126 below ESM-2's
sequence-only baseline (0.661), a surprisingly small gap given that structure
alone provides no amino-acid identity information.

### 6.2 Sequence alone remains the strongest single modality

ESM-2 narrowly beats ESM3-seq on PXD (−0.027 MCC) and MSV8 (−0.023 MCC) and
is flat on MSV7 (0.000). ESM3's doubled parameter count relative to ESM-2
(1.4B vs 650M) does not translate to a sequence-only advantage. The most
likely explanation is that ESM3's sequence pathway was trained alongside
structure as a parallel objective, which leaves it slightly less specialized
than ESM-2's single-objective sequence training. For purely sequence-based
tasks on frozen embeddings, the dedicated sequence model remains the
appropriate choice.

### 6.3 Fusing structure with sequence degrades performance

Comparing ESM3-seq to ESM3-both, which differ only in whether structure is
active:

| Dataset | ΔMCC (ESM3-seq → ESM3-both) |
|---|---|
| PXD | −0.025 |
| MSV7 | −0.040 |
| MSV8 | −0.042 |

The degradation is consistent in direction across all three datasets and
larger in magnitude than any of the individual seed-to-seed standard
deviations. Even though structure alone contains real signal (finding 6.1),
fusing it with sequence under a frozen encoder yields a worse representation
than sequence alone. This is the central empirical finding of Milestone 3.

## 7. Interpretation

Three mechanisms plausibly explain the fusion degradation observed in
finding 6.3. They are listed in order of my confidence; a definitive test
of each is beyond the scope of this milestone.

**Frozen-encoder fusion rigidity.** ESM3 was trained to fuse sequence and
structure through learned attention weights optimized for the pretraining
distribution — a mix of structural-prediction and language-modeling
objectives across millions of proteins. When the encoder is frozen for
downstream use, those fusion weights cannot adapt to a specific task like
acetylation prediction. If the sequence track is strongly informative and
the structure track is weakly so for this task, the frozen fusion weights
will nevertheless mix them in proportions optimized for pretraining, not
inference. The result is predictable: a representation that under-weights
the stronger modality and over-weights the weaker one. Fine-tuning would
address this directly.

**Representation-space dilution.** The 1536-dimensional per-residue vector
produced by ESM3 is a fixed-capacity container. In sequence-only mode, the
full capacity is available for encoding sequence information; in multimodal
mode, that capacity is shared with structural encoding. If sequence alone
would use most of the available representational bandwidth, adding structure
displaces some of the sequence content, net reducing the information
available to the downstream MLP.

**AlphaFold confidence floor.** Our structural input is derived from
AlphaFold 2 predictions with mean pLDDT 70.5. ESM3's structure encoder was
pretrained on experimentally resolved PDB structures, which are generally
higher confidence. Predicted structures may introduce systematic noise that
the frozen fusion mechanism cannot filter out, acting more as adversarial
input than as useful signal. This hypothesis is testable by rerunning the
experiment only on sites whose AlphaFold pLDDT is above, say, 85.

All three mechanisms predict the same next experiment: **fine-tuning ESM3**
with a parameter-efficient method such as LoRA on our training sites. If
fine-tuning closes the gap between ESM3-seq and ESM3-both, the frozen-fusion
hypothesis is supported. If it does not, the AlphaFold-confidence hypothesis
becomes more likely and the representation-dilution hypothesis remains open.

## 8. Caveats

**Test set composition differs slightly across modes.** Because `seq`
mode includes sites whose proteins have no AlphaFold model (dropped in the
other two modes), the within-column comparisons between ESM3-seq and the
other ESM3 cells are not byte-identical. On PXD this difference is 295
sites. The direction of the fusion-degradation effect holds consistently
across datasets of different sizes and composition profiles, so the
conclusion is unlikely to be an artefact of this slight test-set
difference — but a byte-identical rerun that restricts all three ESM3
modes to the common intersection of covered sites is a reasonable follow-up.

**Three seeds per cell.** Standard deviations across seeds range from
0.002 to 0.060 MCC, and all three datasets agree on the direction of
every reported effect. Nevertheless, confidence intervals at n=3 are
wide. Scaling to 10 seeds would be cheap (approximately one hour of
total compute) and would tighten the statistical claims.

**Scope is frozen embeddings only.** Every claim in this milestone is
scoped to the frozen-encoder regime with a 2-layer MLP downstream. A
fine-tuned ESM3 may well show the opposite pattern — that is the central
unresolved question. The conclusion "fusing hurts" should be read as
"fusing hurts *in this setup*", not as a general claim about multimodal
protein models.

## 9. Scripts and files

The complete Milestone 3 implementation lives in the following files:

| Path | Role |
|---|---|
| `scripts/fetch_alphafold.py` | Download AlphaFold PDBs by UniProt accession |
| `scripts/parse_pdb_backbone.py` | Verify sequences and extract N/CA/C per residue |
| `scripts/parse_backbone.sbatch` | CPU job driver for the PDB parse |
| `scripts/extract_esm3.py` | Run ESM3 with `--mode seq | struct | both`; fill atom37 slots 0/1/2 with N/CA/C |
| `scripts/esm3.sbatch` | GPU job driver for ESM3 extraction (takes mode as argument) |
| `scripts/train_esm3.py` | Train 2-layer MLP on frozen embeddings, using the CD-HIT split |
| `scripts/train_esm3.sbatch` | GPU job driver for training (takes mode as argument) |
| `scripts/esm3_tigris.sbatch`, `train_esm3_tigris.sbatch` | GH200 variants for RC's Tigris partition |

Output files produced:

- `structure/alphafold_backbone.csv.gz` — 5.6M residues × (position, residue, N xyz, CA xyz, C xyz, pLDDT)
- `outputs_esm3/embeddings_{seq,struct,both}.npy` — float32 arrays of shape (n_sites, 1536)
- `outputs_esm3/embedding_index_{seq,struct,both}.csv.gz` — site metadata
- `outputs_esm3/results_cdhit_high_{seq,struct,both}.csv` — per-seed MCC / AUROC / AUPRC

## 10. Reproducing Milestone 3 on RIT RC

```bash
cd ~/ptm-levels

# Step 1 — Extract N/CA/C from AlphaFold PDBs (CPU, ~6 min)
sbatch scripts/parse_backbone.sbatch

# Step 2 — Three ESM3 extractions (A100, ~35 min each)
sbatch scripts/esm3.sbatch seq
sbatch scripts/esm3.sbatch struct
sbatch scripts/esm3.sbatch both

# Step 3 — Three MLP training runs (A100, ~2 min each)
sbatch scripts/train_esm3.sbatch seq
sbatch scripts/train_esm3.sbatch struct
sbatch scripts/train_esm3.sbatch both
```

Total compute budget: approximately 2.5 hours on one A100 or equivalent.

## 11. Summary

Milestone 3 extended the Milestone 2 pipeline from sequence-only (ESM-2) to
multimodal (ESM3 with sequence + structure), using AlphaFold-derived N/CA/C
backbone coordinates and the same CD-HIT 0.7 protein-level split as the
baseline. A controlled four-way ablation (ESM-2, ESM3-seq, ESM3-struct,
ESM3-both) yielded three findings: structure alone contains measurable
acetylation signal (MCC 0.287–0.535); sequence alone remains the strongest
single modality (ESM-2 beats ESM3-seq slightly); and fusing structure with
sequence in a frozen encoder consistently degrades performance by 0.025 to
0.042 MCC. The most likely cause is the inability of a frozen multimodal
encoder to adaptively re-weight modality contributions for a specific
downstream task, which fine-tuning with a parameter-efficient method is
positioned to address in future work.
