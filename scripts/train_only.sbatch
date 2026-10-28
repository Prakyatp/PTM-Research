#!/bin/bash
# Re-run training only (embeddings already exist). Minutes on a GPU, hours on CPU --
# the MLP is small but there are 12 cells x 3 seeds and the matrices are large.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/train_only.sbatch
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=02:00:00
#SBATCH --job-name=ptm-train
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn
[ -f data_cdhit/embeddings.npy ] || { echo "embeddings.npy missing -- run cdhit.sbatch first"; exit 1; }
nvidia-smi || { echo "no GPU visible"; exit 1; }

# 1. negative control -- every cell must come back at AUROC ~0.50
python scripts/train_cdhit.py --ambiguous drop --shuffle \
       --out data_cdhit/level_matrix_results_shuffled.csv

# 2. the real runs, now logging the stopping epoch
python scripts/train_cdhit.py --ambiguous drop
python scripts/train_cdhit.py --ambiguous positive \
       --out data_cdhit/level_matrix_results_ambpos.csv

# 4. RATIO EXPERIMENT: same data, same splits, same CD-HIT -- only the class ratio
#    changes. Every train and test set undersampled to exactly 1:1. If the earlier
#    (pre-CD-HIT) numbers come back, the ratio was the whole story.
python scripts/train_cdhit.py \
       --levels testing/levels_balanced.csv.gz \
       --out    testing/results_balanced.csv

# 5. OUR OWN DATA, CD-HIT'd and balanced 1:1 -- trained against OUR embedding store,
#    not the CD-HIT one, since these sites come from our level tables.
if [ -f testing/levels_ourdata_cdhit.csv.gz ]; then
    python scripts/train_cdhit.py \
           --levels testing/levels_ourdata_cdhit.csv.gz \
           --index  outputs/embeddings_index.csv \
           --emb    outputs/embeddings.npy \
           --out    testing/results_ourdata_cdhit.csv
else
    echo "skipping our-data run -- generate it first with scripts/cdhit_ourdata.py"
fi

echo; echo "=== leakage check ==="
python scripts/check_leakage.py

# 6. OUR DATA, rebuilt the way he built his: CD-HIT 0.7, 80/20 by cluster,
#    NATURAL class ratios (no 1:1), train and test ratios matched.
#    The last remaining difference between the two pipelines.
if [ -f data_allk/embeddings.npy ]; then
    python scripts/train_cdhit.py --data_dir data_allk \
           --out testing/results_ourdata_natural.csv
else
    echo "skipping: data_allk/embeddings.npy not built yet"
fi
