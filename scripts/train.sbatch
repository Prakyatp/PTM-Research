#!/bin/bash
# Level cross-testing: fills the six 2x2 MCC matrices.
#
#   cd ~/ptm-levels && mkdir -p logs && sbatch scripts/train.sbatch
#
# 3 datasets x 2 High variants x 4 cells x 3 runs = 72 MLP fits, each on 3k-20k sites of
# 1280-d frozen vectors. Minutes on a GPU, under an hour on CPU. A GPU is requested because
# it is cheap here and makes re-runs painless; drop --gres and add --cpu to the python call
# if the queue is busy.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=02:00:00
#SBATCH --job-name=ptm-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
python scripts/train_levels.py
