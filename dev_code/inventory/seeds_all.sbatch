#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J seeds_all
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# Submitted by submit_all_seeds.py as an array. FOLDER holds task_<k>.txt with lines
# "<study path relative to results/>,<seeds>". A failed study does not stop the others.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
failed=0
while IFS=',' read -r study seeds <&3; do
    python dev_code/models_revised/refit_seeds.py --study-dir "results/${study}" \
        --seeds ${seeds} || { echo "FAILED: ${study}"; failed=1; }
done 3<"${FOLDER}/task_${SLURM_ARRAY_TASK_ID}.txt"
exit ${failed}
