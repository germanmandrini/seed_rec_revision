#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH -t 02:00:00
#SBATCH -J cb_importance
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err
# Feature importance of the selected CatBoost models (needs SEASON = pre or in).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
python dev_code/models_revised/testing/catboost_importance.py --season ${SEASON} \
    --out results/testing_trials/catboost_importance_${SEASON}
