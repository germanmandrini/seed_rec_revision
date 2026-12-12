#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH -t 08:00:00
#SBATCH -J abl_vhist
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Ablation: the selected pre-season CatBoost (GH+, yield_gap, same hyperparameters) refitted
# without v_first, v_last and v_age; 20 seeds on the validation and the testing trials.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
S=dev_code/models_revised/testing/bagfeatures_testing.py
for POOL in validation testing; do
  python $S --study-dir results/bag_features/CatBoost__yield_gap --pool $POOL \
      --out results/testing_trials/ablation_vhist/$POOL --seeds $(seq 1 20) \
      --drop v_first v_last v_age
done
