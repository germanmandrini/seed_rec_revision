#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J bag_imp
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Feature importance of the linear bag (pre-season and in-season), from member coefficients.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=dev_code/models_revised/testing
python $T/bag_importance.py --season pre --out results/testing_trials/importance2_pre --workers 16
python $T/bag_importance.py --season in --out results/testing_trials/importance2_in --workers 16
