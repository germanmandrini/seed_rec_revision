#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -q standby
#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH -t 00:20:00
#SBATCH -J rank_sweep
#SBATCH -o results/logs/%x_%j.out
#SBATCH -e results/logs/%x_%j.err

# Resubmits the ranking studies an array did not finish (at most 3 attempts each).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate.sh
python dev_code/inventory/submit_cells.py --pool cpu --submit
