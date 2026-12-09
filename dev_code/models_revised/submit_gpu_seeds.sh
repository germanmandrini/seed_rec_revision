#!/bin/bash
# Seeds 1-20 for all 15 GPU studies (stage 1: FT-Transformer and TabNet in both
# seasons, LSTM-weather in-season; 3 targets each), so GPU models are scored as
# seed averages like the CPU ones. Each refit = the study's best tuning
# iteration retrained with another seed (refit_seeds.py), predicting the validation
# rows.
# smallgpu allows 8 submitted jobs per user (QOS smallgpu-qpart), so studies are
# packed into 6 jobs of <= ~4 h estimated GPU time each (12 h limit):
#   FT pre (3) + LSTM in (3) | FT in (3) | TabNet pre kg_ha+rel | TabNet pre gap
#   | TabNet in kg_ha+rel | TabNet in gap
# Jobs whose studies all have 20 seeds on disk, or already queued, are skipped.
# Env: GPU_QOS (normal), DRY=1 (print only)
# Usage: bash dev_code/models_revised/submit_gpu_seeds.sh
set -euo pipefail
shopt -s nullglob
cd /home/mandrini/repositories/seed_rec_revision_v2
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
GPU_QOS=${GPU_QOS:-normal}
DRY=${DRY:-0}
D=dev_code/models_revised
T=$RES/tuning
queued=$(squeue --me -h -o "%j")
n_sub=0

JOBS=(  # name|study dirs relative to results/tuning
    "FT-pre_LSTM-in|FT-Transformer/preseason/yield_kg_ha FT-Transformer/preseason/yield_rel FT-Transformer/preseason/yield_gap LSTM-weather/inseason/yield_kg_ha LSTM-weather/inseason/yield_rel LSTM-weather/inseason/yield_gap"
    "FT-in|FT-Transformer/inseason/yield_kg_ha FT-Transformer/inseason/yield_rel FT-Transformer/inseason/yield_gap"
    "TabNet-pre_a|TabNet/preseason/yield_kg_ha TabNet/preseason/yield_rel"
    "TabNet-pre_b|TabNet/preseason/yield_gap"
    "TabNet-in_a|TabNet/inseason/yield_kg_ha TabNet/inseason/yield_rel"
    "TabNet-in_b|TabNet/inseason/yield_gap"
)
for j in "${JOBS[@]}"; do
    IFS='|' read -r label rels <<<"$j"
    name="refit__G__$label"
    studies=""
    for r in $rels; do
        [[ -f $T/$r/tuning_iterations.parquet ]] || { echo "missing study $r"; exit 1; }
        seeds_on_disk=("$RES/seeds/tuning/$r"/seed_*.parquet)
        [[ ${#seeds_on_disk[@]} -ge 20 ]] || studies+="$T/$r "
    done
    if [[ -z $studies ]]; then echo "seeds done: $name"; continue; fi
    if grep -qx "$name" <<<"$queued"; then echo "queued: $name"; continue; fi
    if [[ $DRY == 1 ]]; then
        echo "DRY submit: $name -> $studies"
    else
        sbatch -q "$GPU_QOS" -J "$name" --export=ALL,STUDIES="$studies" \
            $D/refit_gpu.sbatch
        echo "submit: $name ($(wc -w <<<"$studies") studies)"
    fi
    n_sub=$((n_sub + 1))
done
echo "submitted $n_sub jobs (GPU_QOS=$GPU_QOS, DRY=$DRY)"
