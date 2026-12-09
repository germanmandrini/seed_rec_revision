#!/bin/bash
# Step 4: copy the three study files of each sampled study to results/check/rerun/ and
# submit the rerun jobs. Refuses to run if results/check/rerun exists.
# Usage (from the repository root): bash dev_code/check/c4_submit.sh
set -euo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
OUT=$PWD/results/check/rerun
[[ ! -e $OUT ]] || { echo "exists, not overwriting: $OUT"; exit 1; }

CPU_STUDIES="
tuning_factorial/CatBoostRanker-YetiRank/preseason/geo/brand_only/yield_kg_ha
tuning_factorial/CatBoostRanker-QueryRMSE/preseason/geo/brand_pack_scn/yield_gap
tuning_phaseC/CatBoost/inseason/geo+weather/brand_pack/yield_pct
tuning_phaseC/XGBoost-NDCG/preseason/geo+SSURGO+GH/brand_scn/yield_gap
tuning/XGBoost/preseason/yield_kg_ha
tuning_ndcg3/LightGBM-LambdaRank-NDCG3/preseason/geo+SSURGO+GH/brand_scn/yield_gap
tuning/LightGBM/preseason/yield_gap
tuning_factorial/RandomForest/preseason/geo/brand_only/yield_gap
tuning_factorial/ElasticNet/preseason/geo+SSURGO+GH/brand_name/yield_kg_ha
tuning_factorial/MLP-256x128x64/inseason/geo+weather+GH/brand_name_scn/yield_rel
"
GPU_STUDIES="
tuning/FT-Transformer/preseason/yield_kg_ha
tuning/TabNet/preseason/yield_kg_ha
tuning/LSTM-weather/inseason/yield_rel
"
mkdir -p "$OUT/logs"
gpu_dirs=""
for s in $CPU_STUDIES $GPU_STUDIES; do
    for seed in 1 2; do
        [[ -f results/seeds/$s/seed_$seed.parquet ]] || { echo "no stored seed: $s"; exit 1; }
    done
    mkdir -p "$OUT/$s"
    cp results/$s/{run_info.json,tuning_iterations.parquet,best_params.json} "$OUT/$s/"
done
for s in $GPU_STUDIES; do gpu_dirs+="$OUT/$s "; done

export SEED_REC_RESULTS=$OUT
LOG=(-o "$OUT/logs/%x_%j.out" -e "$OUT/logs/%x_%j.err")
J=dev_code/check/c4_jobs.sbatch
STUDIES=$(echo $CPU_STUDIES) MODE=studies sbatch "${LOG[@]}" -J c4_cpu \
    -c 16 --mem=32G -t 04:00:00 --export=ALL "$J"
MODE=blup sbatch "${LOG[@]}" -J c4_blup -c 4 --mem=16G -t 02:00:00 --export=ALL "$J"
MODE=bag sbatch "${LOG[@]}" -J c4_bag -c 32 --mem=60G -t 04:00:00 --export=ALL "$J"
sbatch "${LOG[@]}" -J c4_gpu --export=ALL,STUDIES="$gpu_dirs",SEEDS="1 2" \
    dev_code/models_revised/refit_gpu.sbatch
