#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=17
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J rank
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# Submitted by submit_cells.py as an array. FOLDER holds task_<k>.txt.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
source dev_code/inventory/run_cells.sh
run_cells "${FOLDER}/task_${SLURM_ARRAY_TASK_ID}.txt"
