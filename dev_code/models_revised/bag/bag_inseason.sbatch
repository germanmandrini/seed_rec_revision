#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=32
#SBATCH -t 02:00:00
#SBATCH -J bag_in
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# In-season linear bag; submit from the repository root.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python dev_code/models_revised/bag/bag_run.py --workers "${SLURM_CPUS_PER_TASK}" --season in
