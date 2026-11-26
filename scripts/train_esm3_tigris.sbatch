#!/bin/bash
# MLP training on frozen ESM3 embeddings, Tigris (GH200) version.
# Use when tier3 A100s are saturated. Training is minutes either way, so this
# is only useful if the tier3 queue is deep.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs
#   sbatch scripts/train_esm3_tigris.sbatch seq
#   sbatch scripts/train_esm3_tigris.sbatch struct
#   sbatch scripts/train_esm3_tigris.sbatch both
#SBATCH --partition=urgent
#SBATCH --account=proteome
#SBATCH --time=01:00:00
#SBATCH --job-name=ptm-esm3-train-tigris
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%A-%j.out

set -euo pipefail
MODE="${1:-}"
case "$MODE" in
    seq|struct|both) ;;
    *) echo "usage: sbatch $0 {seq|struct|both}"; exit 2 ;;
esac

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ptm

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn

[ -f "outputs_esm3/embeddings_${MODE}.npy" ] || { \
    echo "missing outputs_esm3/embeddings_${MODE}.npy (run esm3_tigris.sbatch ${MODE} first)"; exit 1; }
[ -f data_cdhit/levels.csv.gz ] || { echo "missing data_cdhit/levels.csv.gz"; exit 1; }

nvidia-smi || { echo "no GPU"; exit 1; }

python scripts/train_esm3.py --mode "$MODE"
