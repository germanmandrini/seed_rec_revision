#!/bin/bash
# Preseason improvement round (members chosen on validation trials).
# Members = best factorial cell of the top-4 preseason families by validation delta:
#   CatBoostRanker-YetiRank geo+SSURGO+GH brand_scn       yield_gap  (stage-1 cell)
#   XGBoost                 geo+SSURGO+GH brand_name_pack yield_kg_ha
#   CatBoostRanker-QueryRMSE geo          brand_pack_scn  yield_gap
#   RandomForest            geo           brand_only      yield_gap
# Phase A (this script, PHASE=A): per member
#   1. refit_seeds.py: best iteration refit with seeds 1-4 (seed 42 = tuning run)
#   2. tune.py: new 50-iteration study with numeric group geo+SSURGO+GH+GHplus
#      (same family, categorical group and target) -> results/tuning_ghplus/
# Phase B (PHASE=B, after the GH+ studies finish): seeds 1-4 for the GH+ studies.
# Phase C (PHASE=C): 12 new studies -> results/tuning_phaseC/ (all remaining ideas):
#   GH++ (geo+SSURGO+GH+GHplus2) for the 4 members (their cat group and target);
#   on the YetiRank cell features (geo+SSURGO+GH, brand_scn):
#     LightGBM-LambdaRank, XGBoost-NDCG (yield_gap relevance labels),
#     CatBoostRanker-YetiRankPairwise (20 tuning iterations, reduced space),
#     CatBoostRanker-YetiRank-CTR (categorical settings tuned),
#     CatBoost and XGBoost with target yield_pct (within-trial percentile),
#     CatBoostRanker-YetiRank trained on trials with >= 15 genotypes (min15),
#     CatBoostRanker-YetiRank with recency weights (half-life 2 years).
# Phase D (PHASE=D, after C): seeds 1-4 for every phase-C study.
# Phase E (PHASE=E): seeds 5-20 (SEED_BLOCKS) for all 20 studies, one job per 4 seeds.
# CPUS=N / MEM=12G / TIME=4:00:00 override cores / memory / time (standby max 4 h); HOLD=1 submits held (released by a throttle).
# Usage: [QOS=normal] [CPUS=10] [HOLD=1] [PHASE=A|B|C|D|E] [DRY=1] bash dev_code/models_revised/submit_preseason_improve.sh
set -euo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
QOS=${QOS:-normal}
PHASE=${PHASE:-A}
DRY=${DRY:-0}
D=dev_code/models_revised
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
GHP=geo+SSURGO+GH+GHplus
MEMBERS=(
    "CatBoostRanker-YetiRank|$RES/tuning/CatBoostRanker-YetiRank/preseason/yield_gap|brand_scn|yield_gap"
    "XGBoost|$RES/tuning_factorial/XGBoost/preseason/geo+SSURGO+GH/brand_name_pack/yield_kg_ha|brand_name_pack|yield_kg_ha"
    "CatBoostRanker-QueryRMSE|$RES/tuning_factorial/CatBoostRanker-QueryRMSE/preseason/geo/brand_pack_scn/yield_gap|brand_pack_scn|yield_gap"
    "RandomForest|$RES/tuning_factorial/RandomForest/preseason/geo/brand_only/yield_gap|brand_only|yield_gap"
)
queued=$(squeue --me -h -o "%j")
sub() {  # name, then sbatch args
    local name=$1; shift
    if grep -qx "$name" <<<"$queued"; then echo "queued: $name"; return; fi
    echo "submit: $name"
    [[ $DRY == 1 ]] || sbatch -J "$name" -q "$QOS" ${CPUS:+-c $CPUS} ${MEM:+--mem=$MEM} ${TIME:+-t $TIME} ${HOLD:+-H} $LOGS "$@"
}
n_done() {  # completed tuning iterations of a study dir
    [[ -f $1/study.db ]] || { echo 0; return; }
    python3 -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);print(c.execute(\"select count(*) from trials where state='COMPLETE'\").fetchone()[0])" "$1/study.db"
}
if [[ $PHASE == E ]]; then
    # Phase E: more seeds for all 20 finished studies (4 members, 4 GH+, 12 phase C).
    # One job per study per block of 4 seeds; refit_seeds.py skips existing seeds.
    SEED_BLOCKS=${SEED_BLOCKS:-"5-8 9-12 13-16 17-20"}
    dirs=()
    for m in "${MEMBERS[@]}"; do
        IFS='|' read -r fam dir cg tgt <<<"$m"
        dirs+=("$dir" "$RES/tuning_ghplus/$fam/preseason/$GHP/$cg/$tgt")
    done
    while IFS= read -r f; do dirs+=("$(dirname "$f")"); done \
        < <(find "$RES/tuning_phaseC" -name run_info.json | sort)
    for sdir in "${dirs[@]}"; do
        sd=$RES/seeds/${sdir#$RES/}
        [[ $(ls "$sd"/seed_[1-4].parquet 2>/dev/null | wc -l) -eq 4 ]] || { echo "no seeds 1-4: $sdir"; continue; }
        tag=$(echo "${sdir#$RES/}" | tr '/' '_')
        for b in $SEED_BLOCKS; do
            seeds=$(seq -s ' ' ${b%-*} ${b#*-})
            missing=0
            for s in $seeds; do [[ -f $sd/seed_$s.parquet ]] || missing=1; done
            [[ $missing == 1 ]] || { echo "done: $tag seeds $b"; continue; }
            sub "refit__E__${tag}__s$b" \
                --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $sdir --seeds $seeds" \
                $D/run_python.sbatch
        done
    done
    exit 0
fi
if [[ $PHASE == C || $PHASE == D ]]; then
    GH2=geo+SSURGO+GH+GHplus2
    YC="geo+SSURGO+GH|brand_scn"
    # family|num group|cat group|target|extra tune args|n_iter
    STUDIES=(
        "CatBoostRanker-YetiRank|$GH2|brand_scn|yield_gap||50"
        "XGBoost|$GH2|brand_name_pack|yield_kg_ha||50"
        "CatBoostRanker-QueryRMSE|$GH2|brand_pack_scn|yield_gap||50"
        "RandomForest|$GH2|brand_only|yield_gap||50"
        "LightGBM-LambdaRank|$YC|yield_gap||50"
        "XGBoost-NDCG|$YC|yield_gap||50"
        "CatBoostRanker-YetiRankPairwise|$YC|yield_gap||20"
        "CatBoostRanker-YetiRank-CTR|$YC|yield_gap||50"
        "CatBoost|$YC|yield_pct||50"
        "XGBoost|$YC|yield_pct||50"
        "CatBoostRanker-YetiRank|$YC|yield_gap|--train-filter min15|50"
        "CatBoostRanker-YetiRank|$YC|yield_gap|--recency-halflife 2|50"
    )
    for st in "${STUDIES[@]}"; do
        IFS='|' read -r fam ng cg tgt vx niter <<<"$st"
        suf=""
        [[ $vx == *min15* ]] && suf="__min15"
        [[ $vx == *recency* ]] && suf="__rec2"
        sdir=$RES/tuning_phaseC/$fam/preseason/$ng/$cg/$tgt$suf
        tag="${fam}__${ng}__${cg}__${tgt}${suf}"
        if [[ $PHASE == C ]]; then
            if [[ $(n_done "$sdir") -ge $niter ]]; then echo "done: $sdir"; continue; fi
            extra="--num-group $ng --cat-group $cg --out-root $RES/tuning_phaseC $vx"
            [[ -d $sdir ]] && extra="$extra --resume"
            sub "tune__C__$tag" \
                --export=ALL,FAMILY=$fam,FSET=preseason,TARGET=$tgt,N_ITER=$niter,EXTRA="$extra" \
                $D/tune.sbatch
        else
            if [[ $(n_done "$sdir") -lt $niter ]]; then echo "not finished: $sdir"; continue; fi
            sd=$RES/seeds/${sdir#$RES/}
            if [[ $(ls "$sd"/seed_[1-4].parquet 2>/dev/null | wc -l) -eq 4 ]]; then echo "seeds done: $sdir"; continue; fi
            sub "refit__C__$tag" \
                --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $sdir --seeds 1 2 3 4" \
                $D/run_python.sbatch
        fi
    done
    exit 0
fi
for m in "${MEMBERS[@]}"; do
    IFS='|' read -r fam dir cg tgt <<<"$m"
    ghdir=$RES/tuning_ghplus/$fam/preseason/$GHP/$cg/$tgt
    if [[ $PHASE == A ]]; then
        sub "refit__${fam}__${cg}__${tgt}" \
            --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $dir --seeds 1 2 3 4" \
            $D/run_python.sbatch
        if [[ -f $ghdir/tuning_iterations.parquet ]] && \
            [[ $(python3 -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);print(c.execute(\"select count(*) from trials where state='COMPLETE'\").fetchone()[0])" "$ghdir/study.db") -ge 50 ]]; then
            echo "done: $ghdir"; continue
        fi
        extra="--num-group $GHP --cat-group $cg --out-root $RES/tuning_ghplus"
        [[ -d $ghdir ]] && extra="$extra --resume"
        sub "tune__${fam}__preseason__${GHP}__${cg}__${tgt}" \
            --export=ALL,FAMILY=$fam,FSET=preseason,TARGET=$tgt,EXTRA="$extra" \
            $D/tune.sbatch
    else
        sub "refit__${fam}__${GHP}__${cg}__${tgt}" \
            --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $ghdir --seeds 1 2 3 4" \
            $D/run_python.sbatch
    fi
done
