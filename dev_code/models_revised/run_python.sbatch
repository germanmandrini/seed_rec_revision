#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J py
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Run one script of dev_code/models_revised as a batch job:
#   sbatch -J refit__X --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir ... --seeds 1 2" \
#       dev_code/models_revised/run_python.sbatch

set -eo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
echo "SCRIPT=${SCRIPT} ARGS=${ARGS} CPUS=${SLURM_CPUS_PER_TASK} NODE=$(hostname)"
python dev_code/models_revised/${SCRIPT} ${ARGS}
