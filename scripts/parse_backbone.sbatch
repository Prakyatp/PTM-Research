#!/bin/bash
# Parse AlphaFold PDBs -> N/CA/C backbone coordinates.
#
#   cd ~/ptm-levels && git pull && mkdir -p logs && sbatch scripts/parse_backbone.sbatch
#
# No GPU. Fast (~10-20 min). Output: structure/alphafold_backbone.csv.gz
#SBATCH --partition=tier3
#SBATCH --account=proteome
#SBATCH --time=01:00:00
#SBATCH --job-name=ptm-parse-backbone
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
eval "$(conda shell.bash hook)"
conda activate ptm

[ -d structure/pdb_cache ] || { echo "missing structure/pdb_cache (run AlphaFold fetch first)"; exit 1; }
[ -f data/human.fasta.gz ] || { echo "missing data/human.fasta.gz"; exit 1; }

python scripts/parse_pdb_backbone.py
