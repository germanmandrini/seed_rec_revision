# Soybean genotype recommendation: model comparison

Predicts which soybean genotype to plant in a field trial and compares models with a
historical ranking benchmark (HRB) on 295 validation trials. Read `PLAN.md` first.

## Terminology
- **Timing** (`timing` in the code, tables and folder names) is the prediction time: `preseason`
  (information available before planting; no weather of the season) or `inseason` (adds
  the observed weather of the growing season, months M0 to M4). In the manuscript: pre-season
  and in-season.
- **Validation trials**: 295 trials with 15 to 19 seen genotypes (model development).
  **Testing trials**: 345 trials with 20 or more seen genotypes (final comparison, run once).

## Layout
- `dev_code/data/`: data preparation (`D0_run_data_sequence.py` runs D1-D4).
- `dev_code/features/`: `F1_get_features_optimized.py` (weather, soil), then
  `aggregate_features.py` (one row per trial x genotype).
- `dev_code/models_revised/`: `common.py` (data, pools, HRB, folds), `models.py`,
  `tune.py`, `refit_seeds.py`, `timing.py`, `blup.py`, `score_topk.py`, `bag/`, Slurm
  submit scripts (run them from the repository root).
- `results/` (not in git): `data/` (feature files), `tuning*/` (one folder per study:
  `run_info.json`, `tuning_iterations.parquet`, `best_params.json`), `seeds/` (20-seed
  predictions), `blup/`, `bag/`.
- `models_index/candidates.csv`: the studies that have seed predictions.
- `reports/tables/validation_topk.csv`: top-1 and top-5 per model.

## Run
```bash
source ./activate.sh
python dev_code/models_revised/score_topk.py        # compare all models
python dev_code/models_revised/blup.py              # BLUP (refuses to overwrite)
```

## Status of the code
- Model code has run. The copy predicts validation candidates only.
- The data and feature scripts (D1-D4, F1) have **not** been run from this repository.
  They write to `data_work/` (home quota is 25 GB; check sizes first), read the raw
  inputs listed in `CLAUDE.md`, and skip Google Sheets output.
- Study databases and per-iteration predictions are not included.
