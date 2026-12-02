# Milestone 3 — ESM3 Multimodal Ablation

Results and methods for the ESM3 (sequence + structure) extension of the
lysine acetylation prediction pipeline. This document is the primary record
of what was done, what was found, and what the numbers mean.

Author: Prakyat Prakash
Advisor: Dr. K.C. Dukka
Date finalized: 2026-11-30

---

## TL;DR

A four-way ablation on frozen embeddings (ESM-2 baseline + ESM3 in three
input-track configurations) on the same CD-HIT 0.7 split and training
recipe as Milestone 2. The headline:

- **Structure alone has real signal** (MCC 0.287 / 0.234 / 0.535)
- **Sequence alone is strongest** (ESM-2 ≳ ESM3-seq by a small margin)
- **Fusing structure with sequence in a frozen encoder hurts** (−0.025 to
  −0.042 MCC vs sequence alone)

For acetylation prediction with frozen embeddings, sequence captures what
matters. Adding structure under fixed fusion weights degrades the
representation. The natural next step is a fine-tuned fusion (LoRA on
ESM3) so the model can learn to weight the two tracks for this task.

---

## Experimental setup held constant across all four columns

| Setting | Value |
|---|---|
| Split | CD-HIT 0.7 clusters, protein-level 80/20 (same as Milestone 2) |
| Split source | `data_cdhit/levels.csv.gz` |
| Downstream model | 2-layer MLP, hidden = 512, ReLU, dropout 0.4 |
| Optimizer | AdamW, lr = 1e-3, weight decay = 1e-2 |
| Loss | BCE + pos_weight |
| Batch size | 1024 |
| Max epochs | 100 (early stopping on val AUPRC, patience 10) |
| Validation | 10% of train proteins, same RNG seed per run as Milestone 2 |
| Scaling | StandardScaler fit on train, applied to val/test |
| Threshold selection | argmax MCC on val, 97 thresholds in [0.02, 0.98] |
| Seeds | 3 per cell (varies only MLP init and val carving) |
| Ambiguous sites | dropped |

The ONLY variables across the four columns are:

- Which encoder (ESM-2 vs ESM3)
- Which ESM3 input tracks are active (seq / struct / both)

---

## What changed vs the first Milestone 3 attempt

Three real methodological fixes.

### 1. Full N/CA/C backbone coords (the critical fix)

The first run supplied only α-carbon coordinates (1 of 37 atom slots). ESM3's
structure VQ-VAE requires **three backbone atoms per residue** to construct
a per-residue frame:

```
esm/models/vqvae.py :: StructureTokenEncoder.encode
  298:  coords = coords[..., :3, :]
  213:  assert coords.size(-1) == 3 and coords.size(-2) == 3, "need N, CA, C"
  299:  affine, affine_mask = build_affine3d_from_coordinates(coords=coords)
  317:  z = z.masked_fill(~affine_mask.unsqueeze(2), 0)
```

With only CA filled, `build_affine3d_from_coordinates` could not construct
the per-residue frame — N and C were NaN. `affine_mask` ended up False for
every residue, and line 317 zeroed the encoder output everywhere. **The
structure track was effectively silent in the first run.**

Re-extracted full N/CA/C from the AlphaFold PDB cache. New file:
`structure/alphafold_backbone.csv.gz` (177 MB, 5.6M residues, 98% pass
sequence verification). Any residue missing even one of {N, CA, C} drops
the whole protein, same strictness as the earlier CA-only run.

### 2. Use Milestone 2's CD-HIT split, not a fresh random split

The first run applied a fresh random 80/20 by protein, which confounded
the comparison with Milestone 2 (where split differences could explain
some of the MCC delta). Now reads `data_cdhit/levels.csv.gz` and applies
the per-site train/test assignment directly. Val-split RNG seed matched to
Milestone 2's `run`, not `1000 + run`.

### 3. Three ESM3 input configurations, not just one

Previously ran only "sequence + CA structure." Now runs three ablations
so the contribution of each modality is attributable:

| Mode | Sequence track | Structure track |
|---|---|---|
| `seq` | real amino acids | nothing (coordinates not passed) |
| `struct` | all `<mask>` tokens (keep `<bos>`/`<eos>`) | real N/CA/C |
| `both` | real amino acids | real N/CA/C |

---

## Results

### MCC — High→High, mean ± std over 3 seeds

| Dataset | ESM-2 (M2) | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| PXD | **0.679** | 0.652 ± 0.004 | 0.287 ± 0.042 | 0.627 ± 0.030 |
| MSV7 | **0.361** | 0.361 ± 0.017 | 0.234 ± 0.060 | 0.321 ± 0.005 |
| MSV8 | **0.661** | 0.638 ± 0.021 | 0.535 ± 0.002 | 0.596 ± 0.017 |

### AUROC — High→High, mean ± std over 3 seeds

| Dataset | ESM-2 (M2) | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| PXD | **0.931** | 0.928 ± 0.003 | 0.734 ± 0.008 | 0.913 ± 0.003 |
| MSV7 | 0.818 | 0.798 ± 0.009 | 0.719 ± 0.025 | 0.786 ± 0.008 |
| MSV8 | **0.912** | 0.906 ± 0.003 | 0.837 ± 0.001 | 0.892 ± 0.002 |

### Per-seed detail (ESM3 runs)

**ESM3-seq**
```
PXD   run 0: MCC 0.650  AUROC 0.928
PXD   run 1: MCC 0.657  AUROC 0.926
PXD   run 2: MCC 0.650  AUROC 0.931
MSV7  run 0: MCC 0.367  AUROC 0.791
MSV7  run 1: MCC 0.342  AUROC 0.795
MSV7  run 2: MCC 0.374  AUROC 0.808
MSV8  run 0: MCC 0.637  AUROC 0.904
MSV8  run 1: MCC 0.659  AUROC 0.909
MSV8  run 2: MCC 0.617  AUROC 0.904
```

**ESM3-struct**
```
PXD   run 0: MCC 0.334  AUROC 0.736
PXD   run 1: MCC 0.251  AUROC 0.725
PXD   run 2: MCC 0.277  AUROC 0.741
MSV7  run 0: MCC 0.166  AUROC 0.690
MSV7  run 1: MCC 0.261  AUROC 0.733
MSV7  run 2: MCC 0.277  AUROC 0.735
MSV8  run 0: MCC 0.537  AUROC 0.838
MSV8  run 1: MCC 0.535  AUROC 0.836
MSV8  run 2: MCC 0.533  AUROC 0.838
```

**ESM3-both**
```
PXD   run 0: MCC 0.653  AUROC 0.916
PXD   run 1: MCC 0.635  AUROC 0.913
PXD   run 2: MCC 0.593  AUROC 0.910
MSV7  run 0: MCC 0.326  AUROC 0.781
MSV7  run 1: MCC 0.319  AUROC 0.781
MSV7  run 2: MCC 0.316  AUROC 0.795
MSV8  run 0: MCC 0.576  AUROC 0.894
MSV8  run 1: MCC 0.603  AUROC 0.889
MSV8  run 2: MCC 0.608  AUROC 0.893
```

Full CSVs: `outputs_esm3/results_cdhit_high_{seq,struct,both}.csv`

---

## Per-dataset coverage

Sites in `data_cdhit/levels.csv.gz` (level=high) → sites with an ESM3
embedding (after dropping Ambiguous + proteins missing from the mode's
embedding store):

| Dataset | CD-HIT sites | ESM3-seq | ESM3-struct | ESM3-both |
|---|---|---|---|---|
| PXD | 7,952 | 6,244 (78.5%) | 5,949 (74.8%) | 5,949 (74.8%) |
| MSV7 | 12,693 | 12,402 (97.7%) | 11,941 (94.1%) | 11,941 (94.1%) |
| MSV8 | 20,321 | 18,817 (92.6%) | 17,705 (87.1%) | 17,705 (87.1%) |

Why coverage differs by mode: `seq` keeps proteins with no AlphaFold model;
`struct` and `both` require AlphaFold (and strict N/CA/C extraction). PXD
coverage is lower because Milestone 2's High-B labels and Dr. Dukka's CD-HIT
split differ slightly in the sites they include.

---

## Findings

### 1. Structure alone contains real signal

ESM3-struct achieves MCC 0.287 / 0.234 / 0.535, well above chance on all
three datasets. The N/CA/C fix made this measurable for the first time.
With the original CA-only input, ESM3's structure encoder could not build
frames and the structure track was zeroed.

### 2. Sequence alone is the strongest signal

ESM-2 narrowly beats ESM3-seq on PXD (−0.027) and MSV8 (−0.023) and is
flat on MSV7. ESM3's 1.4B-parameter scale does not translate to a
sequence-only advantage over ESM-2 (650M). Plausibly because ESM3's
sequence pathway was trained alongside structure as a parallel objective,
so it is slightly less specialized than ESM-2's single-objective training.

### 3. Fusing structure with sequence in a frozen encoder hurts

| Dataset | ESM3-seq → ESM3-both ΔMCC |
|---|---|
| PXD | −0.025 |
| MSV7 | −0.040 |
| MSV8 | −0.042 |

Consistent degradation on all three datasets. The direction is clear
despite the slight test-set coverage difference between modes.

---

## Interpretation

Three plausible explanations for finding 3, in rough confidence order:

1. **Frozen-encoder limitation.** ESM3 was trained to fuse the two tracks
   through learned attention. Freezing the encoder means the fusion
   weights stay at values optimized for the pretraining distribution, not
   for acetylation prediction specifically. The structure track adds
   consistent noise that can't be down-weighted.
2. **Representation dilution.** The 1536-dim per-residue vector now has
   to encode two modalities instead of one. If sequence alone saturates
   the effective capacity, the structure contribution displaces useful
   sequence signal.
3. **AlphaFold confidence.** Mean pLDDT across our 5.6M residues is 70.5.
   ESM3 was trained on PDB structures, which are generally higher
   confidence. Noisier structural input may be actively misleading rather
   than merely weak.

All three predict the same next experiment: **fine-tune ESM3 with LoRA on
our training sites**. If the encoder can re-learn to weight the structure
track for this task, ESM3-both should at minimum match ESM3-seq.

---

## Caveats

### Test-set composition differs slightly by mode

`seq` includes sites whose proteins have no AlphaFold model; `struct` and
`both` drop them. On PXD, ESM3-seq runs on 6,244 test-eligible sites vs
5,949 for the other two modes. The within-column deltas are large enough
that the direction holds, but the comparison is not byte-identical.

**One-line fix available:** restrict all three modes to the intersection
of sites covered by all three embedding stores. Would eliminate the
caveat but is unlikely to change the direction of any finding.

### Only three seeds

Standard deviations across seeds are small (0.004 to 0.060 MCC), and all
three datasets move in the same direction across the three comparisons.
Still, 95% CIs on single-dataset deltas are wide at n=3. If stronger
statistical claims are needed, re-running at 10 seeds is cheap (~1 hour
total compute).

### Frozen-only

This is one point on the frozen-encoder axis. A fine-tuned run (LoRA on
ESM3) may show the opposite pattern. The conclusion "fusing hurts" is
scoped to **frozen, 2-layer-MLP downstream, acetylation**, not a general
claim about multimodal protein models.

---

## Reproducing on RIT RC

End-to-end pipeline, from a clean clone of the repo on RC:

```bash
cd ~/ptm-levels

# 1. Extract N/CA/C from AlphaFold cache (CPU, ~6 min)
sbatch scripts/parse_backbone.sbatch

# 2. Three ESM3 extractions (A100 GPU, ~35 min each)
sbatch scripts/esm3.sbatch seq
sbatch scripts/esm3.sbatch struct
sbatch scripts/esm3.sbatch both

# 3. Three MLP training runs (A100 GPU, ~2 min each)
sbatch scripts/train_esm3.sbatch seq
sbatch scripts/train_esm3.sbatch struct
sbatch scripts/train_esm3.sbatch both
```

Outputs land in `outputs_esm3/`:

```
outputs_esm3/
├── embeddings_{seq,struct,both}.npy            float32 (n_sites, 1536)
├── embedding_index_{seq,struct,both}.csv.gz    UniProt, Position_Old, Position_New
├── results_cdhit_high_{seq,struct,both}.csv    per-seed MCC / AUROC / AUPRC etc.
└── embeddings_{seq,struct,both}.done.npy       resume state
```

If tier3 A100s are saturated, use the Tigris versions (GH200, needs
separate conda env for aarch64):

```bash
sbatch scripts/esm3_tigris.sbatch both
sbatch scripts/train_esm3_tigris.sbatch both
```

---

## Scripts touched this milestone

- `scripts/parse_pdb_backbone.py` — new. Extracts N/CA/C per residue.
- `scripts/parse_backbone.sbatch` — new. CPU job driver.
- `scripts/extract_esm3.py` — rewritten. Adds `--mode {seq,struct,both}`,
  reads N/CA/C from backbone CSV, fills atom37 slots 0/1/2, mode-aware
  forward pass.
- `scripts/esm3.sbatch` — takes MODE as `$1`.
- `scripts/train_esm3.py` — adds `--mode` shortcut that picks per-mode
  embedding and output paths. Reads CD-HIT split from
  `data_cdhit/levels.csv.gz`.
- `scripts/train_esm3.sbatch` — takes MODE as `$1`.
- `scripts/esm3_tigris.sbatch`, `scripts/train_esm3_tigris.sbatch` — new.
  GH200 variants.

---

## Timeline

| Date | Event |
|---|---|
| 2026-11-16 | First Milestone 3 run (CA-only + random split) — ESM3-both MCC drop 0.017–0.065 |
| 2026-11-23 | Root-caused the CA-only silence — `esm/models/vqvae.py` assertion `"need N, CA, C"` |
| 2026-11-25 | Pushed full ablation pipeline (N/CA/C + mode flags + CD-HIT split) |
| 2026-11-27 | Backbone extraction complete; ESM3-seq and ESM3-struct extractions complete |
| 2026-11-29 | ESM3-both extraction complete; training runs complete |
| 2026-11-30 | All four columns in; this document finalized |
