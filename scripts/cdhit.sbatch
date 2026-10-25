#!/bin/bash
# Embeddings + training for the CD-HIT'd level data, in one job.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/cdhit.sbatch
#
# 25,413 forward passes (vs 13,848 in the earlier run), so budget ~35 min on an A100.
# extract_cdhit.py checkpoints, so if this is killed just resubmit and it resumes.
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=06:00:00
#SBATCH --job-name=ptm-cdhit
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm
export HF_HUB_OFFLINE=1          # model already cached from the login node

# transformers MUST stay on 4.x: in 5.x the ESM rotary embedding goes through a Triton
# kernel that JIT-compiles C at runtime, which fails here because gcc sits behind the
# cluster's "blindfold" wrapper.  fix:  pip install "transformers<5"
python - <<'PY'
import sys, transformers
if int(transformers.__version__.split(".")[0]) >= 5:
    sys.exit(f'transformers {transformers.__version__} will fail here -- pip install "transformers<5"')
print("transformers", transformers.__version__, "ok")
PY

# Check everything the job needs UP FRONT. train_cdhit.py imports sklearn, and finding
# that out after a 35-minute embedding run would waste the allocation.
python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
python -c "import sklearn, pandas, numpy, torch; print('deps ok, torch', torch.__version__)"

for f in data_cdhit/levels.csv.gz data_cdhit/embedding_index.csv.gz data_cdhit/sequences.csv.gz; do
    [ -f "$f" ] || { echo "missing input: $f -- run scripts/prepare_cdhit_levels.py"; exit 1; }
done
echo "input files present"

nvidia-smi || { echo "no GPU visible"; exit 1; }

python scripts/extract_cdhit.py
python scripts/train_cdhit.py --ambiguous drop
python scripts/train_cdhit.py --ambiguous positive --out data_cdhit/level_matrix_results_ambpos.csv

# NEGATIVE CONTROL: labels permuted within each group, class balance preserved.
# A correct pipeline must score AUROC ~0.50 here. Anything higher means leakage.
python scripts/train_cdhit.py --ambiguous drop --shuffle \
       --out data_cdhit/level_matrix_results_shuffled.csv
