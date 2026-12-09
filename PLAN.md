# Plan: genotype recommendation models on the validation trials

## Goal and ground rules
Compare recommendation models, pre-season and in-season, against the historical ranking
benchmark (HRB), and report what improves recommendations.

- Model comparison is on the 295 validation trials (15-19 seen genotypes).
- The 345 testing trials (20 or more seen genotypes) are kept for the final comparison:
  do not predict or score them without the owner's explicit approval.
- AI models and the HRB choose from the same seen genotypes in every trial. Genotype
  history (GH) is leak-free and SoilGrids is not used.
- "Timing" means the prediction time: pre-season (no weather of the season) or in-season
  (adds the observed weather of the season). Code and tables use `preseason` / `inseason`.
- Report models as 20-seed ensembles. The tuning seed (42) is not reported; the
  single-seed spread comes from seeds 1 to 20.
- New code goes in `dev_code/`; existing results are never overwritten.
- Slurm jobs and training need approval. Claude Code stops after each step and waits.

## Metrics
Computed within each trial and then averaged over trials, on the seen pool.

| Metric | Definition | Note |
| --- | --- | --- |
| Top-1 yield, delta | Observed yield of the recommended genotype; delta = model minus HRB | |
| Top-5 yield, delta | Mean observed yield of the five highest-ranked genotypes; delta = model minus HRB | |
| Spearman | Rank correlation between predicted and observed yield within a trial | Whole ranking |
| Top-5, Top-10 overlap | Overlap of predicted and observed top k; chance-adjusted = (overlap − k²/n) / (k − k²/n) | n = seen genotypes in the trial |
| NDCG@3 | Gain = yield minus trial minimum, discounted by position, top 3, over the ideal | Report its random baseline |
| RMSE, RMSE adjusted, R² | On the target scale; adjusted = after centring within trial, kg/ha | Regressors only |

Evaluation is leave-one-year-out over 2021-2025. It is not forward in time: genotype
history and training use years after the held-out one too.

## Phases
Stop after every phase and wait for approval.

| Phase | Content | Trials | Status |
| --- | --- | --- | --- |
| 1 | Validation evidence | 295 validation | Done |
| 2 | Figure and model selection | 295 validation | To do |
| 3 | Evaluation on the testing trials | 345 testing | To do, needs approval |
| 4 | Tables, figures and manuscript | both | To do |
| 5 | Marked-up manuscript | none | To do |

### Phase 1: validation evidence
- Data preparation and features (`results/data/`).
- Tuning: one Optuna study per family x feature group x categorical group x target.
- Seeds 1-20 for the studies in `models_index/candidates.csv` and later rounds
  (genotype-history extensions, ranking objectives).
- BLUP model (`blup.py`).
- Linear bag: 400 regularised linear scorers (`bag/README.md`).
- Top-1 and top-5 comparison (`score_topk.py`).

### Phase 2: figure and model selection
- **Figure** (pre-season only): shows how model metrics relate to recommendation yield.
  Rows: RMSE, RMSE adjusted, Top-5 chance-adjusted, NDCG@3 chance-adjusted (R² dropped:
  it repeats RMSE). Columns: the three targets. Y-axis: yield delta of the recommendation
  vs HRB, one point per tuning iteration, with the rank correlation on each panel. The
  metric and the yield are computed on different validation trials (scenario x year
  halves); the same-trials version goes to the supplement. RMSE rows for regressors
  only. Per-iteration predictions are not included here, so they are regenerated
  (`dev_code/figure/`).
- **Selection** for each timing, on the validation trials only, using 20-seed ensembles.
  The selection rule is not set: agree it with the owner.
- Write the choice to a file and show the figure and the choice. Then stop.

### Phase 3: evaluation on the testing trials
Starts only with the owner's explicit approval. The current code predicts validation
trials only, so this needs new code.
- For each held-out year, train on all other years (including their validation trials)
  with the chosen hyperparameters and 20 seeds.
- Score the chosen model for each timing, the HRB, and ex-post Top-1 and Top-5 random.
- Save one tidy predictions table: trial, scenario, year, configuration, seed, genotype,
  prediction, observed yield.
- Statistics: cluster bootstrap by scenario-by-year cell, 10,000 draws; letters showing
  which yield deltas differ.

### Phase 4: tables, figures and manuscript

| Output | Trials | Content |
| --- | --- | --- |
| Table 2 | validation | Best configuration per model family: mean yield, RMSE adjusted, Spearman, Top-10 chance-adjusted, NDCG@3 with random baseline, ensemble value, single-seed SD |
| Tables 3 and 4 | validation | Top-20 configurations, pre-season and in-season, same columns |
| Table 5 | testing | HRB, ex-post Top-1, ex-post Top-5 random, AI pre-season, AI in-season: delta with CI, wins, ties, losses, n |
| Figure | validation | Metrics vs yield, pre-season |

- Captions of Tables 2 to 4 say: validation trials with 15 to 19 seen genotypes, 20-seed
  ensembles.
- The manuscript is not in this repository. The owner provides a copy; keep an unchanged
  original beside it and never push without being asked.

### Phase 5: marked-up manuscript
Starts only after the manuscript edits are approved.
- Run latexdiff between the original and the edited manuscript, flattening included
  files so tables and figures are covered.
- Compile and save `reports/diff.pdf`; fix compile errors and report any that remain.

## Keep in mind
- Many models and variants have been compared on the validation trials, so validation
  results of the best ones are optimistic. 
- Bootstrap intervals over location-years do not account for that search.
