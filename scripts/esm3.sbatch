#!/bin/bash
# ESM3 (sequence / structure / both) extraction, driven by $1.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs
#   sbatch scripts/esm3.sbatch seq      # ESM3 using sequence track only
#   sbatch scripts/esm3.sbatch struct   # ESM3 using structure track only
#   sbatch scripts/esm3.sbatch both     # ESM3 using sequence + structure (main setup)
#
# ~8,389 proteins -> ~8,500 windows, ~40 min on A100 per mode. Checkpointed
# every 100 windows so a walltime kill resumes from the same mode's .done.npy.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=06:00:00
#SBATCH --job-name=ptm-esm3
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A-%j.out

set -euo pipefail
MODE="${1:-}"
case "$MODE" in
    seq|struct|both) ;;
    *) echo "usage: sbatch $0 {seq|struct|both}"; exit 2 ;;
esac

eval "$(conda shell.bash hook)"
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
