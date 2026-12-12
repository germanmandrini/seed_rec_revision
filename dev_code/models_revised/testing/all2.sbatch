#!/bin/bash
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH -t 02:00:00
#SBATCH -J all2
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err
# Refit one rich-set study (seeds 1-20) and predict every trial with >= 2 seen genotypes
# (validation trials excluded). Resumable: existing seed files are skipped.
# Needs SEASON (pre|in) and STUDY (folder under results/bag_features[_inseason]).
# Submit from the repo root, e.g.:
#   sbatch -A ciampitti --export=ALL,SEASON=pre,STUDY=CatBoost__yield_gap \
#       dev_code/models_revised/testing/all2.sbatch
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
if [ "$SEASON" = "in" ]; then SRC=results/bag_features_inseason; else SRC=results/bag_features; fi
python dev_code/models_revised/testing/bagfeatures_testing.py --study-dir ${SRC}/${STUDY} \
    --pool all2 --out results/testing_trials/all2_${SEASON} --seeds $(seq 1 20)
