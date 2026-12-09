#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=17
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J fig_full
#SBATCH --array=0-39
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# Figure sample, CPU families; resubmitting continues where it stopped.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python dev_code/figure/refit_figure.py --device cpu --chunk "${SLURM_ARRAY_TASK_ID}" --n-chunks 40
