#!/bin/bash
# Embeddings for the natural-ratio rebuild of our data (data_allk/).
#   cd ~/ptm-levels && mkdir -p logs && sbatch scripts/allk.sbatch
# ~25,500 windows, so roughly 40 min on an A100. Checkpoints; resubmit to resume.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=06:00:00
#SBATCH --job-name=ptm-allk
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm
export HF_HUB_OFFLINE=1

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
python - <<'PY'
import sys, transformers
if int(transformers.__version__.split(".")[0]) >= 5:
    sys.exit('transformers 5.x fails here -- pip install "transformers<5"')
print("transformers", transformers.__version__, "ok")
PY
nvidia-smi || { echo "no GPU"; exit 1; }

python scripts/extract_cdhit.py --data_dir data_allk
python scripts/train_cdhit.py  --data_dir data_allk \
       --out testing/results_ourdata_natural.csv
