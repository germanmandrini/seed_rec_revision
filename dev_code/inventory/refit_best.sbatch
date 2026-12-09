#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=17
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J best_cpu
#SBATCH --array=0-19
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# Best-iteration refits of the CPU studies; submit from the repository root.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python dev_code/inventory/refit_best.py --device cpu --chunk "${SLURM_ARRAY_TASK_ID}" --n-chunks 20
