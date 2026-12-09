"""Feature importance of the linear bag (seed 2026 members), for the manuscript figures.

Each member is a linear scorer on standardised features, so its importance is the share of
its absolute coefficients: |b_f| / sum_f |b_f| (a feature the member did not use gets 0).
The importance of the bag is the mean share over its 400 members, computed per leave-one-year-out
fold on the training rows of that fold (no held-out year and no testing trial is predicted or
scored), then summarised as mean and SD across the 5 folds. Features that are constant within
a trial (site, soil, planting date, number of candidates, ...) are left out, because they add the
same amount to every candidate of a trial and cannot change a ranking; shares are renormalised
over the remaining features. The coefficients are checked
against the scores of bag_model.fit_predict.

Output (never overwritten): <out>/importance_<season>.parquet with feature, group, mean, std
Usage: python testing/bag_importance.py --season pre|in --out <new folder> [--workers 16]
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "bag"))
sys.path.insert(0, HERE)
import bag_model as B  # noqa: E402
import bag_run as R  # noqa: E402
import common as C  # noqa: E402
import pools  # noqa: E402


def coef(cfg, train, held, year):
    """Features, coefficients and scores of one member (same steps as fit_predict)."""
    from sklearn import linear_model

    train = B.training_rows(train, cfg["rows"])
    if cfg.get("bag_trials"):
        rng = np.random.default_rng(cfg.get("bag_seed", 0))
        ids = train["id_trial"].unique()
        keep = rng.choice(ids, int(cfg["bag_trials"] * len(ids)), replace=False)
        train = train[train["id_trial"].isin(keep)]
    num = B.feature_list(cfg["features"], cfg["season"])
    if cfg.get("feature_frac"):
        rng = np.random.default_rng(cfg.get("feature_seed", 0))
        k = max(8, int(round(cfg["feature_frac"] * len(num))))
        num = [num[i] for i in sorted(rng.choice(len(num), k, replace=False))]
    y = B.make_target(train, cfg["target"])
    w = B.weights(train, cfg.get("weight", "none"), year)
    xa, xb = B._matrix(train, held, num, [], scale=True)
    if cfg["loss"] == "ridge":
        m = linear_model.Ridge(**cfg["params"])
        m.fit(xa, y, sample_weight=w)
    else:
        m = linear_model.LogisticRegression(max_iter=2000, **cfg["params"])
        m.fit(xa, (y > 0.5).astype(int), sample_weight=w)
    b = np.ravel(m.coef_)
    score = xb @ b + float(np.ravel(m.intercept_)[0])
    return num, b, score


def job(args):
    season, i, year = args
    train, held = R.FOLDS[year]
    cfg = B.member(season, i)
    num, b, score = coef(cfg, train, held, year)
    if i < 3:
        ref = B.fit_predict(cfg, train, held, year)
        assert np.allclose(score, ref, atol=1e-3 * max(1.0, np.abs(ref).max())), (
            i,
            year,
        )
    return year, num, np.abs(b)


def group_of(name):
    base = name
    for p in ("rel_", "z_"):
        if base.startswith(p):
            base = base[len(p) :]
    if base.startswith("gh_"):
        return "Genotype history (GH)"
    if base.startswith(("mm_", "mz_", "mn_", "blup_")):
        return "Mixed-model effects"
    if base.startswith("h2h"):
        return "Head-to-head records"
    if base.startswith("hh_"):
        return "History in similar trials"
    if base in ("sim_env", "sim_env_w") or base.startswith(
        ("near_", "loc_dev", "sim_wx")
    ):
        return "Similar and nearby environments"
    if base.startswith(("h_", "rec_", "v_", "loc_n")):
        return "History summaries"
    if base.startswith(("prcp", "tmean", "tmin", "tmax", "vpd")):
        return "Weather"
    return "Site, soil and maturity"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", choices=["pre", "in"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists: {args.out}"
    os.makedirs(args.out)
    cache = os.path.join(C.RESULTS, "testing_trials", "bag", "cache")
    df, val_pool, _ = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, "validation")[pools.KEY]
    keys = keys.astype({"product_brand": str}).reset_index(drop=True)
    for y in R.YEARS:
        d = pd.read_parquet(os.path.join(cache, f"fold_{y}.parquet"))
        R.FOLDS[y] = R.split(d, y, keys)
    jobs = [(args.season, i, y) for i in range(R.MEMBERS) for y in R.YEARS]
    with get_context("fork").Pool(args.workers) as p:
        res = p.map(job, jobs, chunksize=5)
    feats = sorted({f for _, num, _ in res for f in num})
    # features that vary among the candidates of a trial; a feature that is constant within
    # trials adds the same amount to every candidate, so it cannot change a ranking
    vary = set()
    for y in R.YEARS:
        train = R.FOLDS[y][0]
        within = train.groupby("id_trial")[feats].std().mean()
        total = train[feats].std()
        vary |= set(
            within.index[(within > 1e-3 * total.where(total > 0, 1.0)).to_numpy()]
        )
    constant = sorted(set(feats) - vary)
    print("constant within trials (left out):", constant, flush=True)
    feats = [f for f in feats if f in vary]
    per_fold = {}
    for year, num, absb in res:
        keep = [k for k, f in enumerate(num) if f in vary]
        sub_f = [num[k] for k in keep]
        w = absb[keep]
        v = per_fold.setdefault(year, pd.Series(0.0, index=feats))
        v[sub_f] += w / max(w.sum(), 1e-12)
    mat = pd.DataFrame({y: v / R.MEMBERS for y, v in per_fold.items()})
    out = pd.DataFrame(
        {
            "feature": mat.index,
            "mean": mat.mean(axis=1).to_numpy(),
            "std": mat.std(axis=1).to_numpy(),
        }
    )
    out["group"] = out["feature"].map(group_of)
    out.sort_values("mean", ascending=False).to_parquet(
        os.path.join(args.out, f"importance_{args.season}.parquet"), index=False
    )
    g = out.groupby("group")["mean"].sum().sort_values(ascending=False)
    print((g / g.sum()).round(3).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
