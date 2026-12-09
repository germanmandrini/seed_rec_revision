#!/bin/bash
# Stage 1: submit one Slurm job per Optuna study (family x feature set x target).
# 13 families x 2 feature sets x 3 targets + LSTM-weather x inseason x 3 targets = 81.
#
# Usage:
#   bash dev_code/models_revised/submit_stage1.sh --dry-run   # print sbatch lines only
#   QOS=standby bash dev_code/models_revised/submit_stage1.sh
#
# Settings (environment variables):
#   QOS       CPU jobs: normal (default, 48-core account limit) | standby (4 h, idle
#             nodes) | burst (8 h, high priority) | preemptible (30 d, preemptable)
#   GPU_QOS   GPU jobs on smallgpu (default normal; partition limit 12 h)
#   N_ITER    tuning iterations per study (default 50)
#   FAMILIES  space-separated subset of families (default: all 14)
#
# Per study:
#   * finished (tuning_iterations.parquet exists) -> skipped
#   * queued or running (same job name in squeue) -> skipped
#   * output folder exists but unfinished         -> resubmitted with --resume
#   * otherwise                                   -> new study
set -euo pipefail

REPO=/home/mandrini/repositories/seed_rec_revision_v2
MR=$REPO/dev_code/models_revised
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
OUT=$RES/tuning
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

QOS=${QOS:-normal}
GPU_QOS=${GPU_QOS:-normal}
N_ITER=${N_ITER:-50}
case "$QOS" in
    standby) CPU_TIME=04:00:00 ;;
    burst) CPU_TIME=08:00:00 ;;
    *) CPU_TIME=1-00:00:00 ;;
esac

ALL="CatBoost CatBoostRanker-QueryRMSE CatBoostRanker-YetiRank XGBoost LightGBM \
RandomForest Ridge Lasso ElasticNet MLP-128x64 MLP-256x128x64 FT-Transformer TabNet \
LSTM-weather"
FAMILIES=${FAMILIES:-$ALL}

resources() {
    case "$1" in
        CatBoost*) echo "-p cpu -q $QOS -c 16 --mem=32G -t $CPU_TIME" ;;
        XGBoost | LightGBM | RandomForest) echo "-p cpu -q $QOS -c 8 --mem=24G -t $CPU_TIME" ;;
        Ridge | Lasso | ElasticNet | MLP-*) echo "-p cpu -q $QOS -c 4 --mem=16G -t $CPU_TIME" ;;
        FT-Transformer | TabNet | LSTM-weather)
            echo "-p smallgpu -q $GPU_QOS --gres=gpu:l40:1 -c 64 -t 12:00:00" ;;
        *) echo "unknown family $1" >&2; exit 1 ;;
    esac
}

mkdir -p "$RES/logs"
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
QUEUED=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true)
n_new=0 n_resume=0 n_done=0 n_queued=0

for fam in $FAMILIES; do
    for fset in preseason inseason; do
        [[ "$fam" == "LSTM-weather" && "$fset" == "preseason" ]] && continue
        for tgt in yield_kg_ha yield_gap yield_rel; do
            name="tune__${fam}__${fset}__${tgt}"
            dir="$OUT/$fam/$fset/$tgt"
            extra=""
            if [[ -f "$dir/tuning_iterations.parquet" ]]; then
                n_done=$((n_done + 1)); continue
            elif grep -qx "$name" <<<"$QUEUED"; then
                n_queued=$((n_queued + 1)); continue
            elif [[ -d "$dir" ]]; then
                extra="--resume"; n_resume=$((n_resume + 1))
            else
                n_new=$((n_new + 1))
            fi
            cmd="sbatch -J $name $(resources "$fam") $LOGS \
--export=ALL,FAMILY=$fam,FSET=$fset,TARGET=$tgt,N_ITER=$N_ITER,EXTRA=$extra \
$MR/tune.sbatch"
            if [[ $DRY -eq 1 ]]; then echo "$cmd"; else eval "$cmd"; fi
        done
    done
done
echo "new=$n_new resume=$n_resume skipped_done=$n_done skipped_queued=$n_queued" \
    "(QOS=$QOS, GPU_QOS=$GPU_QOS, N_ITER=$N_ITER, dry_run=$DRY)"
