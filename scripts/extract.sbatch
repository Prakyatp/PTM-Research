#!/bin/bash
# ESM-2 650M embedding extraction for the level cross-testing.
#
#   cd ~/ptm-levels && mkdir -p logs && sbatch scripts/extract.sbatch
#
# ~13,850 forward passes over ~69,700 sites. The merged Colab run did 7,948 passes in 42 min on
# a T4, so budget roughly 90 min on a T4 and less on anything newer. The 4 h walltime below is
# deliberate headroom; the script checkpoints, so if it is killed just resubmit and it resumes.
#
# EDIT THESE THREE LINES FOR RC  ------------------------------------------------------------
#SBATCH --partition=debug          # <-- check `sinfo -o '%P %l %G %D'`; debug may be time-capped
##SBATCH --account=YOUR_ACCOUNT    # <-- uncomment + set if `sacctmgr show assoc user=$USER` lists one
#SBATCH --time=04:00:00            # <-- must be inside the partition's limit
# -------------------------------------------------------------------------------------------
#SBATCH --job-name=ptm-embed
#SBATCH --gres=gpu:1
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
python scripts/extract_embeddings.py

# If the GPU runs out of memory, resubmit with a smaller batch budget (safe to rerun, it resumes):
#   python scripts/extract_embeddings.py --max_tokens 4096
