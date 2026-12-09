# Linear bag

An ensemble of 400 regularised linear scorers (ridge or L2 logistic regression), each
fitted to a random subset of training trials and of features. For a trial, each member's
scores are standardised over the candidates and averaged. Pre-season (no weather), no
categorical variables.

- Features (`features*.py`, `mixed.py`): site and variety, genotype history, mixed-model
  effects, history summaries, similar and nearby environments, head-to-head records, and
  the same relative to the other candidates of the trial.
- Members (`bag_model.member`): loss, feature set, training rows, weights, fraction of
  features and of trials, penalty and target are drawn at random per member.
- Leakage rule: held-out rows use history from all other years; training rows of year y
  use years other than y and the held-out year. `bag_run.py` tests this by scrambling
  each year's yields and refitting.
- `results/bag/preds/`: seed 2026 is the model; seeds 1-20 redraw the 400 members.
- Run: `python bag/bag_run.py --workers 32` (needs `SEED_REC_RESULTS` pointing to a
  folder without a `bag/`, as it never overwrites).

The design (ranges of the random settings, features) came from comparing about 21,000
results on the validation trials, so its validation scores are optimistic.
