#!/bin/bash
# ESM-2 650M embedding extraction for the level cross-testing.
#
#   cd ~/ptm-levels && mkdir -p logs && sbatch scripts/extract.sbatch
#
# ~13,850 forward passes over ~69,700 sites. The merged Colab run did 7,948 passes in 42 min on
# a T4; an A100 is several times quicker, so expect well under an hour. The 4 h walltime is
# headroom -- the script checkpoints, so if it is killed just resubmit and it resumes.
#
# Partitions available here (sinfo): tier3 / sporc / sporc-gpu all have a100 and h100 with a
# 20-day limit; debug has a100:2 capped at 1 day; scavenger is preemptible, avoid it.
# If tier3 is busy or rejects the account, swap in sporc-gpu or debug -- nothing else changes.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=04:00:00
#SBATCH --job-name=ptm-embed
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

# Compute nodes may have no outbound internet. Pre-cache the model ONCE from the login node:
#   conda activate ptm
#   python -c "from transformers import AutoModel, AutoTokenizer; n='facebook/esm2_t33_650M_UR50D'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"
# then this keeps the job from trying to reach the network:
export HF_HUB_OFFLINE=1

nvidia-smi || { echo "no GPU visible -- check --gres and --partition"; exit 1; }

# transformers MUST stay on 4.x. In 5.x, ESM's rotary embedding goes through
# modeling_rope_utils, and torch 2.14 dispatches that matmul to a Triton kernel. Triton then
# JIT-compiles a C helper at runtime, which fails on RC because gcc is hidden behind the
# "blindfold" wrapper. 4.x computes the same thing with plain torch ops and never needs a
# compiler. It is also the version the earlier Colab runs used, so vectors stay comparable.
#   fix:  pip install "transformers<5"
python - <<'PY'
import sys, transformers
major = int(transformers.__version__.split(".")[0])
if major >= 5:
    sys.exit(f'transformers {transformers.__version__} will fail here -- run: pip install "transformers<5"')
print(f"transformers {transformers.__version__} ok")
PY

python scripts/extract_embeddings.py

# If the GPU runs out of memory, resubmit with a smaller batch budget (safe to rerun, it resumes):
#   python scripts/extract_embeddings.py --max_tokens 4096
