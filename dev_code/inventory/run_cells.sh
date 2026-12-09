# Sourced by the cells_*.sbatch scripts: run every study listed in $1, one per line
# (family,timing,numeric group,categorical group,target). A started study is resumed;
# deep-model studies also get seeds 1-20 after tuning.
# a failed study does not stop the others.
run_cells() {
    local failed=0
    while IFS=',' read -r family timing num cat target <&3; do
        local out="results/tuning_factorial/${family}/${timing}/${num}/${cat}/${target}"
        local n=50 extra=""
        [[ "${family}" == "CatBoostRanker-YetiRankPairwise" ]] && n=20
        [[ -d "${out}" ]] && extra="--resume"
        if [[ ! -f "${out}/tuning_iterations.parquet" ]]; then
            python dev_code/models_revised/tune.py --family "${family}" \
                --feature-set "${timing}" --num-group "${num}" --cat-group "${cat}" \
                --target "${target}" --n-iter "${n}" --threads "${SLURM_CPUS_PER_TASK}" \
                ${extra} || { echo "FAILED: ${out}"; failed=1; continue; }
        fi
        # deep models: 20 seeds right after tuning (same GPU job); seeds on disk are skipped
        case "${family}" in
        FT-Transformer | TabNet | LSTM-weather)
            python dev_code/models_revised/refit_seeds.py --study-dir "${out}" \
                --seeds $(seq 1 20) || { echo "FAILED seeds: ${out}"; failed=1; }
            ;;
        esac
    done 3<"$1"
    return ${failed}
}
