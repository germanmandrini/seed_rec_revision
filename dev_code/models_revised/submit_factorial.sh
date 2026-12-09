#!/bin/bash
# Stage 2: full feature-group factorial for the CPU families, one Slurm job per
# Optuna study (family x feature set x numeric group x categorical group x target).
#   11 families x 2 seasons x 4 numeric groups x 8 categorical groups x 3 targets
#   = 2,112 cells; the 66 stage-1 cells (full numeric group + brand_scn) are NOT
#   re-run: their results live in $SEED_REC_RESULTS/tuning/ and are reused in the analysis.
#
# Usage:
#   bash dev_code/models_revised/submit_factorial.sh --dry-run   # print only
#   QOS=standby bash dev_code/models_revised/submit_factorial.sh
#
# Settings (environment variables):
#   QOS       normal | standby (default; 4 h, idle nodes) | burst | preemptible
#   N_ITER    tuning iterations per study (default 50)
#   FAMILIES  space-separated subset (default: the 11 CPU families, cheapest first)
#
# Per study: finished -> skipped; queued/running -> skipped; folder exists but
# unfinished -> resubmitted with --resume; otherwise new.
set -euo pipefail

REPO=/home/mandrini/repositories/seed_rec_revision_v2
MR=$REPO/dev_code/models_revised
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
OUT=$RES/tuning_factorial
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

QOS=${QOS:-standby}
N_ITER=${N_ITER:-50}
case "$QOS" in
    standby) CPU_TIME=04:00:00 ;;
    burst) CPU_TIME=08:00:00 ;;
    *) CPU_TIME=1-00:00:00 ;;
esac

# cheapest first, so results start arriving early
ALL="Ridge Lasso ElasticNet XGBoost RandomForest LightGBM MLP-128x64 MLP-256x128x64 \
CatBoost CatBoostRanker-QueryRMSE CatBoostRanker-YetiRank"
FAMILIES=${FAMILIES:-$ALL}

PRE_NUM="geo geo+SSURGO geo+GH geo+SSURGO+GH"
IN_NUM="geo+weather geo+SSURGO+weather geo+weather+GH geo+SSURGO+weather+GH"
CATS="brand_only brand_name brand_pack brand_scn brand_name_scn brand_pack_scn \
brand_name_pack brand_name_pack_scn"

resources() {
    case "$1" in
        CatBoost*) echo "-p cpu -q $QOS -c 16 --mem=32G -t $CPU_TIME" ;;
        XGBoost | LightGBM | RandomForest) echo "-p cpu -q $QOS -c 8 --mem=24G -t $CPU_TIME" ;;
        Ridge | Lasso | ElasticNet | MLP-*) echo "-p cpu -q $QOS -c 4 --mem=16G -t $CPU_TIME" ;;
        *) echo "family $1 is not a CPU family" >&2; exit 1 ;;
    esac
}

mkdir -p "$RES/logs"
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
QUEUED=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true)
n_new=0 n_resume=0 n_done=0 n_queued=0 n_stage1=0

for fam in $FAMILIES; do
    res=$(resources "$fam")
    for fset in preseason inseason; do
        if [[ $fset == preseason ]]; then nums=$PRE_NUM; s1=geo+SSURGO+GH; else nums=$IN_NUM; s1=geo+SSURGO+weather+GH; fi
        for num in $nums; do
            for cat in $CATS; do
                for tgt in yield_kg_ha yield_gap yield_rel; do
                    if [[ $num == "$s1" && $cat == brand_scn ]]; then
                        n_stage1=$((n_stage1 + 1)); continue
                    fi
                    name="tf__${fam}__${fset}__${num}__${cat}__${tgt}"
                    dir="$OUT/$fam/$fset/$num/$cat/$tgt"
                    extra=""
                    if [[ -f "$dir/tuning_iterations.parquet" ]]; then
                        n_done=$((n_done + 1)); continue
                    elif grep -qxF "$name" <<<"$QUEUED"; then
                        n_queued=$((n_queued + 1)); continue
                    elif [[ -d "$dir" ]]; then
                        extra="--resume"; n_resume=$((n_resume + 1))
                    else
                        n_new=$((n_new + 1))
                    fi
                    cmd="sbatch -J $name $res $LOGS \
--export=ALL,FAMILY=$fam,FSET=$fset,TARGET=$tgt,N_ITER=$N_ITER,\
EXTRA=--num-group $num --cat-group $cat $extra"
                    if [[ $DRY -eq 1 ]]; then
                        echo "$cmd $MR/tune.sbatch"
                    else
                        sbatch -J "$name" $res $LOGS \
                            "--export=ALL,FAMILY=$fam,FSET=$fset,TARGET=$tgt,N_ITER=$N_ITER,EXTRA=--num-group $num --cat-group $cat $extra" \
                            "$MR/tune.sbatch" >/dev/null
                    fi
                done
            done
        done
    done
done
echo "new=$n_new resume=$n_resume skipped_done=$n_done skipped_queued=$n_queued" \
    "stage1_cells_reused=$n_stage1 (QOS=$QOS, N_ITER=$N_ITER, dry_run=$DRY)"
