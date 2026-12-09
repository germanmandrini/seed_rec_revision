#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=17
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J fig2
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Refit one target of the figure sample; submit from the repository root:
#   sbatch --export=ALL,TARGET=yield_gap,RUN=sample2,N_ITER=3 dev_code/figure/refit.sbatch

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python dev_code/figure/refit_iterations.py --run "${RUN}" --targets "${TARGET}" --n-iter "${N_ITER}"
