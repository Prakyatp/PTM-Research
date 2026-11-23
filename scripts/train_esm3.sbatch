#!/bin/bash
# MLP training on frozen ESM3 embeddings, driven by $1.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs
#   sbatch scripts/train_esm3.sbatch seq      # -> outputs_esm3/results_cdhit_high_seq.csv
#   sbatch scripts/train_esm3.sbatch struct   # -> outputs_esm3/results_cdhit_high_struct.csv
#   sbatch scripts/train_esm3.sbatch both     # -> outputs_esm3/results_cdhit_high_both.csv
#
# Uses Milestone 2's CD-HIT train/test split (data_cdhit/levels.csv.gz) so the
# only variable vs the ESM-2 baseline is the encoder and which tracks are active.
# Minutes per run on A100.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=01:00:00
#SBATCH --job-name=ptm-esm3-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%A-%j.out

set -euo pipefail
MODE="${1:-}"
case "$MODE" in
    seq|struct|both) ;;
    *) echo "usage: sbatch $0 {seq|struct|both}"; exit 2 ;;
esac

eval "$(conda shell.bash hook)"
conda activate ptm

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn

[ -f "outputs_esm3/embeddings_${MODE}.npy" ] || { \
    echo "missing outputs_esm3/embeddings_${MODE}.npy (run esm3.sbatch ${MODE} first)"; exit 1; }
[ -f data_cdhit/levels.csv.gz ] || { echo "missing data_cdhit/levels.csv.gz"; exit 1; }

nvidia-smi || { echo "no GPU"; exit 1; }

python scripts/train_esm3.py --mode "$MODE"
