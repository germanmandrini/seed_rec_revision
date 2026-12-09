#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH -t 08:00:00
#SBATCH -J bagfeat_test
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Check on the validation trials (seed 1 must equal the tuning run), then the 345 testing trials.
# Needs STUDY (folder name under results/bag_features) and SEEDS (e.g. "1 2 3").
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
S=dev_code/models_revised/testing/bagfeatures_testing.py
python $S --study-dir results/bag_features/${STUDY} --pool validation \
    --out results/testing_trials/bag_features_check --seeds 1
python $S --study-dir results/bag_features/${STUDY} --pool testing \
    --out results/testing_trials/bag_features --seeds ${SEEDS}
