#!/bin/bash
# ESM3 extraction on Tigris (GH200) — use when tier3 A100s are saturated.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs
#   sbatch scripts/esm3_tigris.sbatch seq
#   sbatch scripts/esm3_tigris.sbatch struct
#   sbatch scripts/esm3_tigris.sbatch both
#
# GH200 is faster per forward pass than A100 and the urgent partition on tigris
# has a 12h cap (plenty for our ~40 min job). Conda is sourced explicitly
# because the login shell's bashrc doesn't initialise it cleanly on tigris.
#SBATCH --partition=urgent
#SBATCH --account=proteome
#SBATCH --time=06:00:00
#SBATCH --job-name=ptm-esm3-tigris
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A-%j.out

set -euo pipefail
MODE="${1:-}"
case "$MODE" in
    seq|struct|both) ;;
    *) echo "usage: sbatch $0 {seq|struct|both}"; exit 2 ;;
esac

# Tigris: source conda explicitly; login bashrc is not reliable here.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ptm

export HF_HOME=$HOME/.cache/huggingface

python -c "import esm; from esm.models.esm3 import ESM3" 2>/dev/null || \
    pip install -q "esm>=3.0.0"

[ -f data/human.fasta.gz ] || { echo "missing data/human.fasta.gz"; exit 1; }
if [ "$MODE" != "seq" ]; then
    [ -f structure/alphafold_backbone.csv.gz ] || { \
        echo "missing structure/alphafold_backbone.csv.gz (run parse_backbone.sbatch first)"; exit 1; }
fi

nvidia-smi || { echo "no GPU visible"; exit 1; }

python scripts/extract_esm3.py --mode "$MODE"
