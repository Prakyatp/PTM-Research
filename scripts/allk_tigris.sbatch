#!/bin/bash
# Same job as allk.sbatch, submitted to tigris (GH200) instead of sporc (A100).
# tigris has far more free GPUs right now and shares /home with sporcsubmit, so
# the data, embeddings and repo are already present. Only the conda initialisation
# differs -- the login node's bashrc doesn't source conda cleanly.
#
#   cd ~/ptm-levels && mkdir -p logs && sbatch scripts/allk_tigris.sbatch
#SBATCH --partition=urgent
#SBATCH --account=proteome
#SBATCH --time=12:00:00
#SBATCH --job-name=ptm-allk
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
# source conda explicitly rather than relying on the shell -- tigris's bashrc breaks
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ptm
export HF_HUB_OFFLINE=1

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
python - <<'PY'
import sys, transformers, torch
if int(transformers.__version__.split(".")[0]) >= 5:
    sys.exit('transformers 5.x fails here -- pip install "transformers<5"')
print(f"transformers {transformers.__version__}   torch {torch.__version__}   "
      f"cuda {torch.cuda.is_available()}   device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
PY
nvidia-smi | head -12

python scripts/extract_cdhit.py --data_dir data_allk
python scripts/train_cdhit.py  --data_dir data_allk \
       --out testing/results_ourdata_natural.csv
