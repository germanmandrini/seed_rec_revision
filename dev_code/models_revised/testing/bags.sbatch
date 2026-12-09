#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -J test_bag
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Phase 3: linear bags (pre-season and in-season, seeds 1-20) on the 345 testing
# trials. First a validation check: in-season seed 1 must equal the stored predictions.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=dev_code/models_revised/testing
CHK=results/testing_trials/_check_bag_inseason
python $T/bag_testing.py --season in --pool validation --out $CHK --seeds 1 --workers ${SLURM_CPUS_PER_TASK:-32}
python $T/verify_equal.py $CHK/preds/seed_1.parquet results/bag_inseason/preds/seed_1.parquet
python $T/bag_testing.py --season pre --pool testing --out results/testing_trials/bag --workers ${SLURM_CPUS_PER_TASK:-32}
python $T/bag_testing.py --season in --pool testing --out results/testing_trials/bag_inseason --workers ${SLURM_CPUS_PER_TASK:-32}
