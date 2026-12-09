#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH -t 12:00:00
#SBATCH -J bagfeat
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# One family on the linear bag's feature set (tune, then seeds 1-20). Needs FAMILY and TARGET;
# SEASON=in runs the in-season version (output in results/bag_features_inseason).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
SEASON=${SEASON:-pre}
DIR=results/bag_features; [ "$SEASON" = in ] && DIR=results/bag_features_inseason
python dev_code/models_revised/tune_bagfeatures.py --family "${FAMILY}" --target "${TARGET}" \
    --season "${SEASON}" --out "${DIR}/${FAMILY}__${TARGET}"
