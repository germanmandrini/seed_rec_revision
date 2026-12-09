#!/bin/bash
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -o results/logs/%x_%A_%a.out
#SBATCH -e results/logs/%x_%A_%a.err

# One array task = one study of the GH++ cross: tune (Optuna, 50 iterations) then refit seeds 1-20.
# Needs LIST (file with one study per line: family timing num_group cat_group target).
# Submitted by submit_ghpp.sh (sets account, cores, memory, time and the array throttle).
set -eo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
read -r FAM FSET NUM CAT TGT < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "${LIST}")
DIR=results/tuning_factorial/${FAM}/${FSET}/${NUM}/${CAT}/${TGT}
echo "STUDY ${FAM} ${FSET} ${NUM} ${CAT} ${TGT} CPUS=${SLURM_CPUS_PER_TASK} NODE=$(hostname)"
if [[ ! -f ${DIR}/tuning_iterations.parquet ]]; then
    EXTRA=""
    [[ -d ${DIR} ]] && EXTRA="--resume"
    python dev_code/models_revised/tune.py --family "${FAM}" --feature-set "${FSET}" \
        --num-group "${NUM}" --cat-group "${CAT}" --target "${TGT}" --n-iter 50 \
        --threads "${SLURM_CPUS_PER_TASK}" ${EXTRA}
fi
python dev_code/models_revised/refit_seeds.py --study-dir "${DIR}" --seeds $(seq -s ' ' 1 20)
