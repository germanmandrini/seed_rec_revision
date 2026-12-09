#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J deep_cpu
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Deep-model shortlist cell on CPU (no GPU: the code falls back to CPU). Submitted by
# submit_shortlist.py --pool cpu. LIST: the study. A cut study resumes when resubmitted.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
source dev_code/inventory/run_cells.sh
run_cells "${LIST}"
