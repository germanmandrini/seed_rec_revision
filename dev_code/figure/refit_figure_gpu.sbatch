#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p smallgpu
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH --cpus-per-task=64
#SBATCH -t 08:00:00
#SBATCH -J fig_gpu
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'"
python dev_code/figure/refit_figure.py --device gpu
