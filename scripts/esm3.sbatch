#!/bin/bash
# ESM3 (sequence + structure) extraction over our High set.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/esm3.sbatch
#
# ~8,389 proteins -> ~8,500 windows, ~90 min on A100. ESM3-sm is ~1.4 B params
# and needs ~10 GB of GPU memory in fp16. Checkpoints every 100 windows so a
# walltime kill resumes.
#
# NOTE on the repo: EvolutionaryScale deprecated their HF org; the model now
# lives at biohub/esm3-sm-open-v1 and is OPENLY DOWNLOADABLE -- no HF token or
# license acceptance needed.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=06:00:00
#SBATCH --job-name=ptm-esm3
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

export HF_HOME=$HOME/.cache/huggingface      # 5 GB model cached here

python -c "import esm; from esm.models.esm3 import ESM3" 2>/dev/null || \
    pip install -q "esm>=3.0.0"

nvidia-smi || { echo "no GPU visible"; exit 1; }

python scripts/extract_esm3.py --fp16
