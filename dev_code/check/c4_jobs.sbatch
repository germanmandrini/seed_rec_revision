#!/bin/bash
#SBATCH -A ciampitti
#SBATCH -p cpu
#SBATCH -N 1

# Step 4 reruns (CPU jobs). Submitted by c4_submit.sh; resources are set there.
#   MODE=studies  refit seeds 1 and 2 of the studies in $STUDIES
#   MODE=blup     blup.py
#   MODE=bag      bag/bag_run.py, one thread per worker
# Everything is written under $SEED_REC_RESULTS (results/check/rerun).

set -eo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh
T=${SLURM_CPUS_PER_TASK}
[[ $MODE == bag ]] && T=1
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
echo "MODE=${MODE} NODE=$(hostname) CPUS=${SLURM_CPUS_PER_TASK} THREADS=${T} OUT=${SEED_REC_RESULTS}"
D=dev_code/models_revised
case $MODE in
studies)
    for s in ${STUDIES}; do
        python $D/refit_seeds.py --study-dir "${SEED_REC_RESULTS}/${s}" --seeds 1 2
    done
    ;;
blup) python $D/blup.py ;;
bag) python $D/bag/bag_run.py --workers "${SLURM_CPUS_PER_TASK}" ;;
*) echo "unknown MODE" && exit 1 ;;
esac
