#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p smallgpu
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH --cpus-per-task=64
#SBATCH -t 12:00:00
#SBATCH -J refit_gpu
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Seed refits (refit_seeds.py) of one or more GPU studies, run one after another in a
# single GPU job (smallgpu allows only 8 submitted jobs per user). Seeds already on
# disk are skipped by refit_seeds.py, so a resubmitted job resumes where it stopped.
# Normally submitted by submit_gpu_seeds.sh. Env:
#   STUDIES  space-separated study dirs (results/tuning/<family>/<season>/<target>)
#   SEEDS    space-separated seeds (default 1..20)

set -eo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
SEEDS=${SEEDS:-$(seq -s ' ' 1 20)}
echo "NODE=$(hostname) PARTITION=${SLURM_JOB_PARTITION} CPUS=${SLURM_CPUS_PER_TASK}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# fail fast instead of silently training on CPU
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('cuda ok')"
for d in ${STUDIES}; do
    echo "=== ${d} seeds ${SEEDS}"
    python dev_code/models_revised/refit_seeds.py --study-dir "${d}" --seeds ${SEEDS}
done
