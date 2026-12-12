#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=17
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH -J fig_rest
#SBATCH --array=0-5%3
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# Fig. 2: refits of the pre-season studies not yet in the figure (CPU families).
# Resubmitting continues where it stopped (finished refits are skipped).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python dev_code/figure/refit_figure_rest.py --device cpu --chunk "${SLURM_ARRAY_TASK_ID}" --n-chunks 6
