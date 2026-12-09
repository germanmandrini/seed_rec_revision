#!/bin/bash
# Seeds 1-20 for the CPU studies of models_index/candidates.csv (best study per family
# and the top 50 per timing by tuning-seed validation yield). GPU studies run separately
# (submit_gpu_seeds.sh). One standby job per study (16 cores, 4 h limit); studies
# estimated above SPLIT_H hours for 20 seeds get two jobs (seeds 1-10, 11-20).
# refit_seeds.py skips seeds already on disk, so re-running this script resubmits only
# what is missing (jobs already queued are skipped).
# Env: QOS (standby), SPLIT_H (1.5), DRY=1 (print only)
# Usage: bash dev_code/models_revised/submit_seeds.sh
set -euo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
source activate.sh >/dev/null
RES=${SEED_REC_RESULTS:-/home/mandrini/repositories/seed_rec_revision_v2/results}
export SEED_REC_RESULTS=$RES
QOS=${QOS:-standby}
SPLIT_H=${SPLIT_H:-1.5}
DRY=${DRY:-0}
D=dev_code/models_revised
LOGS="-o $RES/logs/%x_%j.out -e $RES/logs/%x_%j.err"
queued=$(squeue --me -h -o "%j")
n_sub=0

# study|estimated hours for 20 seeds
mapfile -t ROWS < <(python - models_index/candidates.csv <<'EOF'
import sys, pandas as pd
c = pd.read_csv(sys.argv[1])
for r in c.loc[~c["gpu"]].itertuples():
    print(f"{r.study}|{r.wall_s * 20 / 3600:.2f}")
EOF
)
for row in "${ROWS[@]}"; do
    IFS='|' read -r rel est <<<"$row"
    sd=$RES/seeds/$rel
    if (( $(echo "$est > $SPLIT_H" | bc) )); then blocks="1-10 11-20"; else blocks="1-20"; fi
    tag=$(tr '/' '_' <<<"$rel")
    for b in $blocks; do
        seeds=$(seq -s ' ' ${b%-*} ${b#*-})
        missing=0
        for s in $seeds; do [[ -f $sd/seed_$s.parquet ]] || missing=1; done
        [[ $missing == 1 ]] || continue
        name="refit__S__${tag}__s$b"
        if grep -qx "$name" <<<"$queued"; then echo "queued: $name"; continue; fi
        if [[ $DRY == 1 ]]; then
            echo "DRY submit: $name (est ${est} h for 20 seeds)"
        else
            sbatch -q "$QOS" -J "$name" $LOGS \
                --export=ALL,SCRIPT=refit_seeds.py,ARGS="--study-dir $RES/$rel --seeds $seeds" \
                $D/run_python.sbatch >/dev/null
            echo "submit: $name"
        fi
        n_sub=$((n_sub + 1))
    done
done
echo "submitted $n_sub jobs (QOS=$QOS, DRY=$DRY)"
