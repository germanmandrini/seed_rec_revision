"""Stacking and rank-averaging of the strong learners, on the validation trials only.

Revised version of the earlier stacking experiment (seed_rec_article/scripts/stacking_ensemble.py).
Base models: the best configuration of each family (as in model_comparison_1.csv), each as its
20-seed ensemble, expressed as within-trial percentile ranks; the linear bag (20 seeds) can be
added. Combiners:
  rank average   equal-weight mean of the base percentile ranks (no fitting)
  Ridge          meta-model on the base ranks, target = within-trial percentile of yield
  LightGBM       same inputs and target, 300 trees, learning rate 0.05, 31 leaves
The meta-models are fitted leave-one-year-out: for each held-out year, on the validation rows of
the other years (their base predictions are themselves out-of-fold), and applied to that year.
Caveat: the base predictions of the other years were made by models that saw the held-out year's
yields, so the meta-model inputs are not strictly independent of the held-out year.
Stacks: the 6 best tuned families ("top6") or all tuned families ("all"), with or without the bag.
Nothing is scored on the testing trials. Confidence intervals: cluster bootstrap over
scenario x year cells of the validation trials (10,000 draws), paired difference to the best single
model.

Output (never overwritten): reports/tables/<tag>.csv
Usage: python stacking_experiment.py --tag stacking_1
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import compare_models as M  # noqa: E402

warnings.filterwarnings("ignore")
N_BOOT = 10_000


def base_scores(D, cmp, timing):
    """DataFrame of 20-seed-ensemble percentile ranks, one column per family, plus the bag."""
    seeds = os.path.join(C.RESULTS, "seeds")
    fam = cmp[(cmp["timing"] == timing) & cmp["n_configs"].notna()]
    fam = fam.sort_values("top1_yield", ascending=False)
    cols = {}
    for _, r in fam.iterrows():
        preds = [D.load(f) for f in M.seed_files(os.path.join(seeds, r["config"]))]
        cols[r["model"]] = np.mean([D.pct_rank(p) for p in preds], axis=0)
    folder = "bag" if timing == "preseason" else "bag_inseason"
    bag = [
        D.load(os.path.join(C.RESULTS, folder, "preds", f"seed_{s}.parquet"))
        for s in range(1, 21)
    ]
    cols["Linear bag"] = np.mean([D.pct_rank(p) for p in bag], axis=0)
    return pd.DataFrame(cols), list(fam["model"])


def nested_loyo(X, y, year, kind):
    pred = np.zeros(len(X))
    for yr in sorted(set(year)):
        tr, te = year != yr, year == yr
        if kind == "ridge":
            m = Ridge(alpha=1.0, random_state=42)
        else:
            m = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                verbose=-1,
                n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),
            )
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = M.Data()
    cmp = pd.read_csv(os.path.join(C.TABLES, "model_comparison_1.csv"))
    hrb_m = D.trial_metrics(D.hrb)
    df, _, _ = C.load_data(verbose=False)
    scn = df.drop_duplicates("id_trial").set_index("id_trial")["scenario"]
    trials = D.cand.groupby(C.TRIAL_KEY, sort=False).first().reset_index()
    cell = (
        trials["id_trial"].map(scn).astype(str) + "_" + trials["year"].astype(str)
    ).factorize()[0]
    n_cells = cell.max() + 1
    cnt = np.bincount(cell, minlength=n_cells).astype(float)
    rng = np.random.default_rng(0)
    w = rng.multinomial(n_cells, np.full(n_cells, 1 / n_cells), size=N_BOOT)
    year = D.cand["year"].to_numpy()
    target = D.pct_rank(D.y)

    def per_trial(score):
        return D.trial_metrics(score)

    rows = []
    for timing in ("preseason", "inseason"):
        S, fams = base_scores(D, cmp, timing)
        tuned = [f for f in fams]
        sets = {
            "top6": tuned[:6],
            "top6+bag": tuned[:6] + ["Linear bag"],
            "all": tuned,
            "all+bag": tuned + ["Linear bag"],
        }
        singles = {
            f: per_trial(S[f].to_numpy())["top1"] for f in tuned + ["Linear bag"]
        }
        best_tuned = max(tuned, key=lambda f: singles[f].mean())

        def record(name, members, method, top1, ref_name):
            ref = singles[ref_name]
            diff = top1 - ref
            boot = (w @ np.bincount(cell, weights=diff, minlength=n_cells)) / (w @ cnt)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(
                dict(
                    timing=timing,
                    stack=name,
                    n_models=len(members),
                    method=method,
                    top1_yield=top1.mean(),
                    delta_vs_hrb=(top1 - hrb_m["top1"]).mean(),
                    reference=ref_name,
                    diff_to_reference=diff.mean(),
                    diff_lo=lo,
                    diff_hi=hi,
                )
            )

        for f in (best_tuned, "Linear bag"):
            record(f, [f], "single (20-seed ensemble)", singles[f], f)
        for name, members in sets.items():
            ref_name = "Linear bag" if "bag" in name else best_tuned
            X = S[members].to_numpy()
            avg = X.mean(axis=1)
            res = {
                "rank average": avg,
                "Ridge": nested_loyo(X, target, year, "ridge"),
                "LightGBM": nested_loyo(X, target, year, "lgbm"),
            }
            for method, score in res.items():
                record(name, members, method, per_trial(score)["top1"], ref_name)
                print(
                    timing, name, method, round(rows[-1]["top1_yield"], 1), flush=True
                )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(df_out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
