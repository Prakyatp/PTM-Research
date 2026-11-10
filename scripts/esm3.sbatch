#!/bin/bash
# ESM3 (sequence + structure) extraction over our High set.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/esm3.sbatch
#
# ~8,389 proteins -> ~8,500 windows, ~90 min on A100. ESM3-sm is ~1.4 B params
# and needs ~10 GB of GPU memory in fp16. Checkpoints every 100 windows so a
# walltime kill resumes.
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

# HF cache in home dir so re-runs don't re-download the 5 GB model.
export HF_HOME=$HOME/.cache/huggingface

# ESM3's inference package -- not shipped with transformers. Install on first run.
python -c "import esm; from esm.models.esm3 import ESM3" 2>/dev/null || \
    pip install -q "esm>=3.0.0"

# the HF token needs to be present and licensed; huggingface-cli login was done
# once on the login node, which wrote ~/.huggingface/token. If this fails here,
# re-run the login.
python -c "
import os, sys
from huggingface_hub import HfFolder, model_info
tok = HfFolder.get_token()
if not tok:
    sys.exit('HF token missing -- run: huggingface-cli login')
try:
    model_info('EvolutionaryScale/esm3-sm-open-v1', token=tok)
except Exception as e:
    sys.exit(f'HF access check failed: {e}\\n-> accept the license at '
             'https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1 and rerun')
print('HF token + ESM3 license ok')
"

nvidia-smi || { echo "no GPU visible"; exit 1; }

python scripts/extract_esm3.py --fp16
