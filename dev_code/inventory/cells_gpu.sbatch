#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p smallgpu
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH --cpus-per-task=64
#SBATCH -t 12:00:00
#SBATCH -J deep
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Submitted by submit_cells.py. LIST: file with the studies of this job.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'"
# refill the queue with further jobs, if there is room
python dev_code/inventory/submit_cells.py --pool gpu --submit || echo "refill failed"
source dev_code/inventory/run_cells.sh
run_cells "${LIST}"
