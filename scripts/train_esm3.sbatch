#!/bin/bash
# MLP training on the ESM3 embeddings, mirroring Milestone 2's ESM-2 run.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/train_esm3.sbatch
#
# Tiny job: 3 datasets x 3 seeds = 9 MLPs, each at most ~100 epochs on frozen
# 1536-d vectors. Minutes on an A100, under an hour on CPU.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=01:00:00
#SBATCH --job-name=ptm-esm3-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
[ -f outputs_esm3/embeddings.npy ] || { echo "missing outputs_esm3/embeddings.npy"; exit 1; }

nvidia-smi || { echo "no GPU"; exit 1; }

[ -f data_cdhit/levels.csv.gz ] || { echo "missing data_cdhit/levels.csv.gz"; exit 1; }

python scripts/train_esm3.py
