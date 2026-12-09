#!/bin/bash
# NDCG@3 round: models trained with an NDCG@3 objective (truncation 3, linear gain on
# yield - trial minimum; see models.NDCG3_FAMILIES), both seasons, on each season's
# best-cell features (as the phase-C studies).
#   families: CatBoostRanker-YetiRank-NDCG3, LightGBM-LambdaRank-NDCG3, XGBoost-NDCG3
#   preseason: geo+SSURGO+GH / brand_scn  / yield_gap
#   inseason : geo+weather   / brand_pack / yield_kg_ha
#   output   : results/tuning_ndcg3/<family>/<season>/<num>/<cat>/<target>/
# Jobs: N_SEG standby tune segments of 4 h per study (afterany, --resume), then
# refits for seeds 1-20 in blocks of 4 (afterok on the last segment).
# Completed studies, seed blocks on disk and queued job names are skipped.
# Env: QOS (standby), TUNE_CPUS/TUNE_MEM (16/32G), REFIT_CPUS/REFIT_MEM (7/8G),
#      N_SEG (3), SEED_BLOCKS ("1-4 5-8 9-12 13-16 17-20"), DRY=1 (print only)
# Usage: bash dev_code/models_revised/submit_ndcg3.sh
set -euo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
QOS=${QOS:-standby}
DRY=${DRY:-0}
N_SEG=${N_SEG:-3}
TUNE_CPUS=${TUNE_CPUS:-16}; TUNE_MEM=${TUNE_MEM:-32G}
REFIT_CPUS=${REFIT_CPUS:-7}; REFIT_MEM=${REFIT_MEM:-8G}
SEED_BLOCKS=${SEED_BLOCKS:-"1-4 5-8 9-12 13-16 17-20"}
NITER=50
ROOT=tuning_ndcg3
D=dev_code/models_revised
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
queued=$(squeue --me -h -o "%j")
n_sub=0

sbatch_() {  # prints job id (or a fake one in DRY mode)
    if [[ $DRY == 1 ]]; then echo "DRY$RANDOM"; return; fi
    sbatch --parsable -q "$QOS" -t 4:00:00 $LOGS "$@"
}
n_done() {
    [[ -f $1/study.db ]] || { echo 0; return; }
    python3 -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);print(c.execute(\"select count(*) from trials where state in ('COMPLETE','FAIL')\").fetchone()[0])" "$1/study.db"
}
refits() {  # study dir, tag, dependency ("" = none)
    local sdir=$1 tag=$2 dep=$3 sd b seeds s missing name
    sd=$RES/seeds/${sdir#$RES/}
    for b in $SEED_BLOCKS; do
        seeds=$(seq -s ' ' ${b%-*} ${b#*-})
        missing=0
        for s in $seeds; do [[ -f $sd/seed_$s.parquet ]] || missing=1; done
        name="refit__N3__${tag}__s$b"
        if [[ $missing == 0 ]]; then echo "seeds done: $name"; continue; fi
        if grep -qx "$name" <<<"$queued"; then echo "queued: $name"; continue; fi
        sbatch_ -J "$name" -c "$REFIT_CPUS" --mem="$REFIT_MEM" ${dep:+--dependency=afterok:$dep} \
            --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $sdir --seeds $seeds" \
            $D/run_python.sbatch >/dev/null
        echo "submit: $name ${dep:+(after $dep)}"
        n_sub=$((n_sub + 1))
    done
}

CELLS=(  # season|num group|cat group|target
    "preseason|geo+SSURGO+GH|brand_scn|yield_gap"
    "inseason|geo+weather|brand_pack|yield_kg_ha"
)
FAMS=(CatBoostRanker-YetiRank-NDCG3 LightGBM-LambdaRank-NDCG3 XGBoost-NDCG3)
for cell in "${CELLS[@]}"; do
    IFS='|' read -r fs ng cg tgt <<<"$cell"
    for fam in "${FAMS[@]}"; do
        sdir=$RES/$ROOT/$fam/$fs/$ng/$cg/$tgt
        tag="${fam}__${fs}"
        last=""
        if [[ $(n_done "$sdir") -ge $NITER ]]; then
            echo "study done: $tag"
        else
            prev=""
            for k in $(seq 1 "$N_SEG"); do
                name="tune__N3__${tag}__seg$k"
                if grep -qx "$name" <<<"$queued"; then
                    echo "queued: $name (re-run after it leaves the queue to chain refits)"
                    continue 2
                fi
                extra="--num-group $ng --cat-group $cg --out-root $RES/$ROOT --resume"
                prev=$(sbatch_ -J "$name" -c "$TUNE_CPUS" --mem="$TUNE_MEM" \
                    ${prev:+--dependency=afterany:$prev} \
                    --export=ALL,FAMILY=$fam,FSET=$fs,TARGET=$tgt,N_ITER=$NITER,EXTRA="$extra" \
                    $D/tune.sbatch)
                echo "submit: $name (segment $k)"
                n_sub=$((n_sub + 1))
            done
            last=$prev
        fi
        refits "$sdir" "$tag" "$last"
    done
done
echo "submitted $n_sub jobs (QOS=$QOS, DRY=$DRY)"
