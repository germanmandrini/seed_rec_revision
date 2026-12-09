"""Model comparison table on the 295 validation trials (pre-season and in-season).

One row per model family and timing: its best configuration (highest 20-seed-ensemble
top-1 yield in reports/tables/models_mean_yield_2.csv), plus HRB, a random pick, BLUP and
the linear bag (20-seed ensemble, pre-season and in-season, and seed 2026). Same candidates (seen genotypes) for every row; validation
trials only. All metrics are computed within each trial and then averaged over trials.

Ensemble = mean within-trial percentile rank of the 20 seeds (the same 20 seeds as in the
ranking table: seeds 1-20 that exist, then the lowest replacements). Columns:
  top1_yield, top5_yield   mean observed yield (kg/ha) of the 1 / 5 best-ranked genotypes
  top1_delta, top5_delta   the same minus the HRB
  spearman                 rank correlation of the ensemble score with observed yield
  top10_adj                overlap of predicted and observed top 10, chance-adjusted
  ndcg3, ndcg3_random, ndcg3_adj   NDCG@3 (gain = yield minus trial minimum), its random
                           baseline, and the chance-adjusted value
  rmse_adj                 regressors only: RMSE after centring errors within trial, on the
                           target scale (see the target column), mean over the 20 seeds
  seed_top1, seed_top1_sd  single-seed top-1 yield: mean and SD over the 20 seeds
  ens_gain                 top1_yield minus seed_top1
The best configuration is chosen on the same trials it is scored on, so its numbers are
optimistic; the linear bag design was also tuned on these trials (bag/README.md).

Output: reports/tables/<tag>.csv (never overwritten unless --overwrite is given)
Usage: python compare_models.py --tag model_comparison_1 [--overwrite]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

KEY = C.TRIAL_KEY + ["product_brand"]
RANKING = os.path.join(C.TABLES, "models_mean_yield_2.csv")
DISC = 1 / np.log2(np.arange(2, 5))


def tie_average(values, score):
    """values in descending score order, averaged within tied scores."""
    order = np.argsort(-score, kind="stable")
    v, s = values[order].astype(float), score[order]
    group = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
    return (np.bincount(group, v) / np.bincount(group))[group]


class Data:
    def __init__(self):
        df, val_pool, _ = C.load_data(verbose=False)
        folds = C.build_folds(df, val_pool)
        self.cand = pd.concat([f["heldout"] for f in folds])[
            KEY
            + ["yield_kg_ha", "gh_scn_mean_yield_kg_ha"]
            + C.TARGETS[1:]
            + C.EXTRA_TARGETS
        ].reset_index(drop=True)
        trial = self.cand.groupby(C.TRIAL_KEY, sort=False).ngroup().to_numpy()
        self.rows = [np.flatnonzero(trial == t) for t in range(trial.max() + 1)]
        self.y = self.cand["yield_kg_ha"].to_numpy(float)
        self.hrb = self.cand["gh_scn_mean_yield_kg_ha"].to_numpy(float)
        self.trial = trial

    def load(self, path):
        p = pd.read_parquet(path, columns=KEY + ["pred"])
        m = self.cand[KEY].merge(p, on=KEY, how="left", validate="1:1")
        assert m["pred"].notna().all() and len(p) == len(self.cand), path
        return m["pred"].to_numpy(float)

    def pct_rank(self, pred):
        return pd.Series(pred).groupby(self.trial).rank(pct=True).to_numpy()

    def trial_metrics(self, score, target=None, pred=None):
        """Per-trial arrays for one score vector."""
        out = {
            k: np.full(len(self.rows), np.nan)
            for k in ("top1", "top5", "spearman", "top10", "ndcg", "random", "rmse")
        }
        for t, idx in enumerate(self.rows):
            s, obs, n = score[idx], self.y[idx], len(idx)
            order = np.argsort(-s, kind="stable")
            out["top1"][t] = obs[order[:1]].mean()
            out["top5"][t] = obs[order[:5]].mean()
            out["spearman"][t] = np.corrcoef(rankdata(s), rankdata(obs))[0, 1]
            top = np.zeros(n)
            top[np.argsort(-obs, kind="stable")[:10]] = 1
            overlap = tie_average(top, s)[:10].sum()
            out["top10"][t] = (overlap - 100 / n) / (10 - 100 / n)
            gain = obs - obs.min()
            ideal = np.sum(np.sort(gain)[::-1][:3] * DISC)
            if ideal > 0:
                out["ndcg"][t] = np.sum(tie_average(gain, s)[:3] * DISC) / ideal
                out["random"][t] = gain.mean() * DISC.sum() / ideal
            if pred is not None:
                err = pred[idx] - target[idx]
                out["rmse"][t] = np.sqrt(np.mean((err - err.mean()) ** 2))
        return out

    def summarise(self, score, hrb_m, **kw):
        m = self.trial_metrics(score, **kw)
        ndcg, rnd = np.nanmean(m["ndcg"]), np.nanmean(m["random"])
        return dict(
            top1_yield=m["top1"].mean(),
            top1_delta=(m["top1"] - hrb_m["top1"]).mean(),
            top5_yield=m["top5"].mean(),
            top5_delta=(m["top5"] - hrb_m["top5"]).mean(),
            spearman=np.nanmean(m["spearman"]),
            top10_adj=m["top10"].mean(),
            ndcg3=ndcg,
            ndcg3_random=rnd,
            ndcg3_adj=(ndcg - rnd) / (1 - rnd),
            rmse_adj=np.nanmean(m["rmse"]) if "pred" in kw else np.nan,
        )


def seed_files(directory, n=20):
    files = [
        os.path.join(directory, f"seed_{s}.parquet")
        for s in range(1, 200)
        if os.path.exists(os.path.join(directory, f"seed_{s}.parquet"))
    ][:n]
    assert len(files) == n, directory
    return files


def score_group(D, files, hrb_m, target, regressor):
    preds = [D.load(f) for f in files]
    ens = np.round(np.mean([D.pct_rank(p) for p in preds], axis=0), 10)
    row = D.summarise(ens, hrb_m)
    singles = [D.trial_metrics(p)["top1"].mean() for p in preds]
    row["seed_top1"], row["seed_top1_sd"] = np.mean(singles), np.std(singles, ddof=1)
    row["ens_gain"] = row["top1_yield"] - row["seed_top1"]
    if regressor:
        obs = D.cand[target].to_numpy(float)
        rm = [D.trial_metrics(p, obs, p)["rmse"].mean() for p in preds]
        row["rmse_adj"] = np.mean(rm)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert args.overwrite or not os.path.exists(out), f"exists: {out}"
    D = Data()
    hrb_m = D.trial_metrics(D.hrb)
    rank = pd.read_csv(RANKING)
    rank = rank[rank["family"] != "reference"]
    rank = rank[
        ~rank["model"].str.endswith("yield_pct")  # target not used
        & ~rank["model"].str.contains("GHplus")  # extended-GH tests, not retained
        & ~rank["model"]
        .str.split("/")
        .str[-1]
        .str.contains("__")  # training-set variants
    ]
    seeds = os.path.join(C.RESULTS, "seeds")
    rows = []
    for (timing, family), g in rank.groupby(["timing", "family"]):
        best = g.sort_values("ens_top1", ascending=False).iloc[0]
        parts = best["model"].split(os.sep)
        target = parts[-1]
        regressor = "Rank" not in family and "NDCG" not in family
        row = score_group(
            D, seed_files(os.path.join(seeds, best["model"])), hrb_m, target, regressor
        )
        rows.append(
            dict(
                model=family,
                timing=timing,
                n_configs=len(g),
                target=target,
                config=best["model"],
                **row,
            )
        )
        print(timing, family, round(row["top1_yield"], 1), flush=True)
    # references: HRB, BLUP, and the linear bag (20-seed ensemble and seed 2026)
    refs = {
        "HRB": D.hrb,
        "BLUP": D.load(os.path.join(C.RESULTS, "blup", "scores.parquet")),
    }
    for name, s in refs.items():
        rows.append(dict(model=name, timing="preseason", **D.summarise(s, hrb_m)))
    for timing, folder in (("preseason", "bag"), ("inseason", "bag_inseason")):
        preds = os.path.join(C.RESULTS, folder, "preds")
        row = score_group(D, seed_files(preds), hrb_m, None, False)
        rows.append(dict(model="linear bag (20 seeds)", timing=timing, **row))
        s2026 = D.load(os.path.join(preds, "seed_2026.parquet"))
        rows.append(
            dict(
                model="linear bag (seed 2026)",
                timing=timing,
                **D.summarise(s2026, hrb_m),
            )
        )
    trial_mean = np.array([D.y[i].mean() for i in D.rows])
    rows.append(
        dict(
            model="random pick (expected)",
            timing="preseason",
            top1_yield=trial_mean.mean(),
            top1_delta=(trial_mean - hrb_m["top1"]).mean(),
        )
    )
    df = pd.DataFrame(rows).sort_values(
        ["timing", "top1_yield"], ascending=[True, False]
    )
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    cols = ["model", "timing", "n_configs", "top1_yield", "top1_delta", "top5_yield"]
    print(df[cols + ["spearman", "top10_adj", "ndcg3_adj", "seed_top1_sd"]].round(3))


if __name__ == "__main__":
    main()
