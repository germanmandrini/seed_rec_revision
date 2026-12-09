#!/bin/bash
# In-season improvement round: same ideas as the pre-season round
# (submit_preseason_improve.sh), all submitted at once with Slurm dependencies so the
# whole chain runs unattended.
#
# Members = best factorial cell of the top-4 in-season families by validation delta:
#   CatBoostRanker-QueryRMSE geo+weather           brand_pack     yield_kg_ha (best cell)
#   CatBoostRanker-YetiRank  geo+SSURGO+weather    brand_name_scn yield_rel
#   RandomForest             geo+SSURGO+weather+GH brand_pack_scn yield_kg_ha
#   CatBoost                 geo+weather+GH        brand_scn      yield_rel
# New studies (16, 50 tuning iterations unless noted):
#   GH+  (geo+SSURGO+weather+GH+GHplus)  for the 4 members -> results/tuning_ghplus/
#   GH++ (geo+SSURGO+weather+GH+GHplus2) for the 4 members -> results/tuning_phaseC/
#   on the best-cell features (geo+weather, brand_pack, target yield_kg_ha):
#     LightGBM-LambdaRank, XGBoost-NDCG, CatBoostRanker-YetiRankPairwise (20 iter),
#     CatBoostRanker-YetiRank-CTR, CatBoost and XGBoost with target yield_pct,
#     CatBoostRanker-QueryRMSE trained on trials with >= 15 genotypes (min15) and
#     with recency weights (half-life 2 years)                  -> results/tuning_phaseC/
# Jobs:
#   tune: N_SEG standby segments of 4 h per study, chained (afterany) with --resume
#   refit: seeds 1-20 (blocks of 4) per study; members now, new studies afterok on
#          the study's last tune segment
# Studies already complete and seed blocks already on disk are skipped.
# Env: QOS (standby), TUNE_CPUS/TUNE_MEM (16/32G), REFIT_CPUS/REFIT_MEM (7/8G),
#      N_SEG (3), SEED_BLOCKS ("1-4 5-8 9-12 13-16 17-20"), DRY=1 (print only)
# Usage: bash dev_code/models_revised/submit_inseason_improve.sh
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
D=dev_code/models_revised
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
FS=inseason
GHP=geo+SSURGO+weather+GH+GHplus
GH2=geo+SSURGO+weather+GH+GHplus2
BC="geo+weather|brand_pack|yield_kg_ha"
queued=$(squeue --me -h -o "%j")
n_sub=0

sbatch_() {  # prints job id (or a fake one in DRY mode)
    if [[ $DRY == 1 ]]; then echo "DRY$RANDOM"; return; fi
    sbatch --parsable -q "$QOS" -t 4:00:00 $LOGS "$@"
}
n_done() {
    [[ -f $1/study.db ]] || { echo 0; return; }
    python3 -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);print(c.execute(\"select count(*) from trials where state='COMPLETE'\").fetchone()[0])" "$1/study.db"
}
refits() {  # study dir, tag, dependency ("" = none)
    local sdir=$1 tag=$2 dep=$3 sd b seeds s missing name
    sd=$RES/seeds/${sdir#$RES/}
    for b in $SEED_BLOCKS; do
        seeds=$(seq -s ' ' ${b%-*} ${b#*-})
        missing=0
        for s in $seeds; do [[ -f $sd/seed_$s.parquet ]] || missing=1; done
        name="refit__I__${tag}__s$b"
        if [[ $missing == 0 ]]; then echo "seeds done: $name"; continue; fi
        if grep -qx "$name" <<<"$queued"; then echo "queued: $name"; continue; fi
        sbatch_ -J "$name" -c "$REFIT_CPUS" --mem="$REFIT_MEM" ${dep:+--dependency=afterok:$dep} \
            --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $sdir --seeds $seeds" \
            $D/run_python.sbatch >/dev/null
        echo "submit: $name ${dep:+(after $dep)}"
        n_sub=$((n_sub + 1))
    done
}

# 1. seeds for the 4 member cells (studies already complete)
MEMBERS=(
    "CatBoostRanker-QueryRMSE|geo+weather|brand_pack|yield_kg_ha"
    "CatBoostRanker-YetiRank|geo+SSURGO+weather|brand_name_scn|yield_rel"
    "RandomForest|geo+SSURGO+weather+GH|brand_pack_scn|yield_kg_ha"
    "CatBoost|geo+weather+GH|brand_scn|yield_rel"
)
for m in "${MEMBERS[@]}"; do
    IFS='|' read -r fam ng cg tgt <<<"$m"
    sdir=$RES/tuning_factorial/$fam/$FS/$ng/$cg/$tgt
    [[ -f $sdir/tuning_iterations.parquet ]] || { echo "missing member study: $sdir"; exit 1; }
    refits "$sdir" "${fam}__${ng}__${cg}__${tgt}" ""
done

# 2. new studies: family|num group|cat group|target|extra tune args|n_iter|out root
STUDIES=()
for m in "${MEMBERS[@]}"; do
    IFS='|' read -r fam ng cg tgt <<<"$m"
    STUDIES+=("$fam|$GHP|$cg|$tgt||50|tuning_ghplus" "$fam|$GH2|$cg|$tgt||50|tuning_phaseC")
done
IFS='|' read -r bng bcg btg <<<"$BC"
STUDIES+=(
    "LightGBM-LambdaRank|$bng|$bcg|$btg||50|tuning_phaseC"
    "XGBoost-NDCG|$bng|$bcg|$btg||50|tuning_phaseC"
    "CatBoostRanker-YetiRankPairwise|$bng|$bcg|$btg||20|tuning_phaseC"
    "CatBoostRanker-YetiRank-CTR|$bng|$bcg|$btg||50|tuning_phaseC"
    "CatBoost|$bng|$bcg|yield_pct||50|tuning_phaseC"
    "XGBoost|$bng|$bcg|yield_pct||50|tuning_phaseC"
    "CatBoostRanker-QueryRMSE|$bng|$bcg|$btg|--train-filter min15|50|tuning_phaseC"
    "CatBoostRanker-QueryRMSE|$bng|$bcg|$btg|--recency-halflife 2|50|tuning_phaseC"
)
for st in "${STUDIES[@]}"; do
    IFS='|' read -r fam ng cg tgt vx niter root <<<"$st"
    suf=""
    [[ $vx == *min15* ]] && suf="__min15"
    [[ $vx == *recency* ]] && suf="__rec2"
    sdir=$RES/$root/$fam/$FS/$ng/$cg/$tgt$suf
    tag="${fam}__${ng}__${cg}__${tgt}${suf}"
    last=""
    if [[ $(n_done "$sdir") -ge $niter ]]; then
        echo "study done: $tag"
    else
        prev=""
        for k in $(seq 1 "$N_SEG"); do
            name="tune__I__${tag}__seg$k"
            if grep -qx "$name" <<<"$queued"; then
                echo "queued: $name (re-run after it leaves the queue to chain refits)"
                continue 2
            fi
            extra="--num-group $ng --cat-group $cg --out-root $RES/$root $vx --resume"
            prev=$(sbatch_ -J "$name" -c "$TUNE_CPUS" --mem="$TUNE_MEM" \
                ${prev:+--dependency=afterany:$prev} \
                --export=ALL,FAMILY=$fam,FSET=$FS,TARGET=$tgt,N_ITER=$niter,EXTRA="$extra" \
                $D/tune.sbatch)
            echo "submit: $name ${k:+(segment $k)}"
            n_sub=$((n_sub + 1))
        done
        last=$prev
    fi
    refits "$sdir" "$tag" "$last"
done
echo "submitted $n_sub jobs (QOS=$QOS, DRY=$DRY)"
