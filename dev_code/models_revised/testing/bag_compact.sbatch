#!/bin/bash
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Linear bag restricted to the compact feature set (BASE + gSSURGO + GH, + weather in-season),
# on the 295 validation trials, seeds 1-20. Needs SEASON (pre|in). Same code as the rich bag.
set -eo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BAG_FEATURES=base
python dev_code/models_revised/testing/bag_testing.py --season ${SEASON} --pool validation \
    --out results/bag_compact/${SEASON} --workers ${SLURM_CPUS_PER_TASK}
