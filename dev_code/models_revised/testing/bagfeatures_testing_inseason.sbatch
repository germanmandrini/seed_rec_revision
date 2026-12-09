#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH -t 12:00:00
#SBATCH -J bagfeat_test_in
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# In-season version: check on the validation trials (seed 1 must equal the tuning run), then the
# 345 testing trials. Needs STUDY (folder under results/bag_features_inseason) and SEEDS.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
S=dev_code/models_revised/testing/bagfeatures_testing.py
python $S --study-dir results/bag_features_inseason/${STUDY} --pool validation \
    --out results/testing_trials/bag_features_inseason_check --seeds 1
python $S --study-dir results/bag_features_inseason/${STUDY} --pool testing \
    --out results/testing_trials/bag_features_inseason --seeds ${SEEDS}
