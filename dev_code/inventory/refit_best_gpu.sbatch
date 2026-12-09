#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p smallgpu
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH --cpus-per-task=64
#SBATCH -t 04:00:00
#SBATCH -J best_gpu
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Best-iteration refits of the 15 GPU studies; submit from the repository root.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'"
python dev_code/inventory/refit_best.py --device gpu
