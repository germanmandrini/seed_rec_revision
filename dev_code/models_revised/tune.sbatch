#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -J tune
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# One Optuna study (family x feature set x target) per job. Normally submitted by
# submit_stage1.sh, which sets cores, memory, partition (GPU families: smallgpu + L40),
# QOS and time limit on the sbatch command line. Manual example:
#   sbatch -J tune__CatBoostRanker-QueryRMSE__preseason__yield_rel \
#       --export=ALL,FAMILY=CatBoostRanker-QueryRMSE,FSET=preseason,TARGET=yield_rel \
#       dev_code/models_revised/tune.sbatch
# Optional: N_ITER (default 50 tuning iterations), EXTRA (e.g. "--resume")

set -eo pipefail
REPO=/home/mandrini/repositories/seed_rec_revision_v2
cd "$REPO"
source activate.sh

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
echo "FAMILY=${FAMILY} FSET=${FSET} TARGET=${TARGET} N_ITER=${N_ITER:-50} EXTRA=${EXTRA:-}"
echo "CPUS=${SLURM_CPUS_PER_TASK} NODE=$(hostname) PARTITION=${SLURM_JOB_PARTITION} QOS=${SLURM_JOB_QOS:-}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    python -c "import torch; print('torch.cuda.is_available =', torch.cuda.is_available())"
fi

python dev_code/models_revised/tune.py \
    --family "${FAMILY}" --feature-set "${FSET}" --target "${TARGET}" \
    --n-iter "${N_ITER:-50}" --threads "${SLURM_CPUS_PER_TASK}" ${EXTRA:-}
