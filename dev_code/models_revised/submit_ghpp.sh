#!/bin/bash
# Cross every CPU family with the GH++ feature set (GH + GH+ + GH++ on top of gSSURGO and,
# in-season, weather): family x timing x 8 categorical groups x 3 targets = 24 studies per
# family and timing, each tuned (50 iterations) and refitted with seeds 1-20.
# Studies already finished (in tuning_factorial or tuning_phaseC) are skipped. One Slurm array per
# account and core class, throttled so that about 10 cores stay idle (change a throttle with
#   scontrol update JobId=<array id> ArrayTaskThrottle=<n>).
# GPU families (FT-Transformer, TabNet, LSTM-weather) are not included.
# Usage: DRY=1 bash dev_code/models_revised/submit_ghpp.sh     (print counts only)
#        bash dev_code/models_revised/submit_ghpp.sh
set -euo pipefail
cd /home/mandrini/repositories/seed_rec_revision_v2
R=results
L=$R/jobs/ghpp
mkdir -p $L $R/logs
DRY=${DRY:-0}
CATS="brand_only brand_name brand_pack brand_scn brand_name_scn brand_pack_scn brand_name_pack brand_name_pack_scn"
declare -A FAMS=(
  [small]="Ridge Lasso ElasticNet MLP-128x64 MLP-256x128x64"
  [mid]="XGBoost-NDCG XGBoost-NDCG3 XGBoost LightGBM-LambdaRank-NDCG3 LightGBM-LambdaRank LightGBM RandomForest"
  [big]="CatBoost CatBoostRanker-QueryRMSE CatBoostRanker-YetiRank CatBoostRanker-YetiRankPairwise CatBoostRanker-YetiRank-NDCG3 CatBoostRanker-YetiRank-CTR"
)
for cls in small mid big; do
  : > $L/$cls.txt
  for fam in ${FAMS[$cls]}; do
    for fset in preseason inseason; do
      if [[ $fset == preseason ]]; then num=geo+SSURGO+GH+GHplus2; else num=geo+SSURGO+weather+GH+GHplus2; fi
      for cat in $CATS; do for tgt in yield_kg_ha yield_gap yield_rel; do
        [[ -f $R/tuning_factorial/$fam/$fset/$num/$cat/$tgt/tuning_iterations.parquet \
        && $(ls $R/seeds/tuning_factorial/$fam/$fset/$num/$cat/$tgt 2>/dev/null | grep -c '^seed_') -ge 20 ]] && continue
        [[ -f $R/tuning_phaseC/$fam/$fset/$num/$cat/$tgt/tuning_iterations.parquet ]] && continue
        echo "$fam $fset $num $cat $tgt" >> $L/$cls.txt
      done; done
    done
  done
  echo "$cls: $(wc -l < $L/$cls.txt) studies"
done
[[ $DRY == 1 ]] && exit 0
# class: cores, memory, time, account, throttle (about 10 of the 96 cores stay idle)
sub() { # class account cores mem time throttle
  n=$(wc -l < $L/$1.txt); [[ $n -gt 0 ]] || return 0
  sbatch -A $2 -J ghpp_$1_$2 -c $3 --mem=$4 -t $5 --array=1-$n%$6 \
    --export=ALL,LIST=$L/$1.txt dev_code/models_revised/ghpp_task.sbatch
}
sub big ciampitti 16 32G 1-00:00:00 1
sub mid ciampitti 8 24G 12:00:00 2
sub small agronomy 4 16G 12:00:00 1
