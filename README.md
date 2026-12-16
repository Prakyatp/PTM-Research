# Lysine Acetylation and Phosphorylation Research

This repository combines experimental PTM label extraction with a capstone study of lysine acetylation prediction. The extraction workflows cover both acetylation and phosphorylation. The ESM-2 and ESM3 model experiments use the three acetylation datasets.

## Explore the project

| Area | What is included |
| --- | --- |
| Research overview | [Live website](https://prakyatp.github.io/PTM_Negatives_Extraction/) · [website source](website/index.html) and [full report](Capstone_report_full.md) ([final PDF](Capstone_report_final.pdf)) |
| Acetylation extraction | [Three workflows](extraction/acetyl/README.md) for PXD005793, MSV000078509, and MSV000082644 |
| Phosphorylation extraction | [Two workflows](extraction/phospho/README.md) for PXD012174 and MSV000078509, plus [filtered and unfiltered S/T/Y datasets](data/phosphorylation/) |
| ESM-2 experiments | [Label definitions](METHODS.md), [CD-HIT splits and training](METHODS_CDHIT.md), [result tables and figures](results/esm2/) |
| Presentations | [Milestone decks and poster](presentations/) |
| ESM3 and AlphaFold | [Structure preparation and modality ablation](MILESTONE3_REPORT.md), [ablation results](RESULTS_MILESTONE3.md) |

## Data and reproducibility

- [Acetylation data](data/) includes unfiltered, filtered balanced, and filtered unbalanced tables for the three studies. The reference FASTA is stored as a gzip archive.
- [Phosphorylation manifest](data/phosphorylation/manifest.csv) identifies the original export and row count of each filtered or unfiltered CSV. The merged exports retain their own directory alongside the two study-specific sets.
- [Model-ready splits](data_cdhit/) contain the sequences, embedding index, and split assignments used in the capstone. [Scripts](scripts/) cover dataset preparation, embedding extraction, structure processing, training, and plotting.
- Upstream mass spectrometry inputs, generated mapping intermediates, AlphaFold PDB caches, and model embedding files are retrieved or regenerated using the workflow documentation and scripts. Local paths in the original HPC job scripts may need to be configured for your environment.

The [original extraction site and workflow documentation](extraction/index.html) are preserved under `extraction/`.
