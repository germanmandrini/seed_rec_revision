#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -J test_cmp
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Phase 3: one comparator (WHICH=xgb or mlp) (best non-bag model per timing) on the 345 testing trials,
# seeds 1-20. First a validation check: seed 1 must equal the stored validation seed.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
T=dev_code/models_revised/testing
R=results/tuning_factorial
XGB=$R/XGBoost-NDCG/preseason/geo+SSURGO+GH/brand_pack/yield_kg_ha
MLP=$R/MLP-128x64/inseason/geo+weather+GH/brand_name_scn/yield_gap
CHK=results/testing_trials/_check_comparators
STUDIES=$XGB; [ "$WHICH" = mlp ] && STUDIES=$MLP
for S in $STUDIES; do
    python $T/refit_testing.py --study-dir $S --pool validation --out $CHK --seeds 1
    python $T/verify_equal.py $CHK/${S#results/}/seed_1.parquet results/seeds/${S#results/}/seed_1.parquet
done
for S in $STUDIES; do
    python $T/refit_testing.py --study-dir $S --pool testing --out results/testing_trials/seeds \
        --seeds $(seq 1 20)
done
