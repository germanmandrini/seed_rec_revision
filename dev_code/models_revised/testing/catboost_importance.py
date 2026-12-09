"""Feature importance of the selected CatBoost models (rich set), for the manuscript figures.

For each setting (pre-season, in-season) the best tuned iteration of the CatBoost study on the rich
set is refitted on the training rows of each leave-one-year-out fold (seed 1, same features and
hyperparameters as the study) and its PredictionValuesChange importance is normalised to shares
that sum to 1 (features and the two categorical features genotype and scenario). Nothing is predicted
or scored on the testing trials. The importance is the mean share over the 5 folds, with the SD
across folds, written in the layout used by plot_bag_importance.py (feature, group, mean, std).

Output (never overwritten): <out>/importance_<season>.parquet
Usage: python testing/catboost_importance.py --season pre|in --out <new folder>
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "bag"))
sys.path.insert(0, HERE)
import bag_importance as BI  # noqa: E402
import bag_run as R  # noqa: E402
import common as C  # noqa: E402
import pools  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

FOLDERS = {"pre": "bag_features", "in": "bag_features_inseason"}


def group_of(name):
    if name in ("product_brand", "scenario"):
        return "Genotype and scenario (categorical)"
    return BI.group_of(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", choices=["pre", "in"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists: {args.out}"
    os.makedirs(args.out)
    import catboost as cb
    import json

    d = os.path.join(C.RESULTS, FOLDERS[args.season], "CatBoost__yield_gap")
    info = json.load(open(os.path.join(d, "run_info.json")))
    num, cat, target = info["num_features"], info["cat_features"], info["target"]
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    best = it.sort_values(["val_yield", "iteration"], ascending=[False, True]).iloc[0]
    params = SU.best_params(d, int(best["iteration"]), "CatBoost")
    df, val_pool, _ = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, "validation")[pools.KEY]
    keys = keys.astype({"product_brand": str}).reset_index(drop=True)
    cache = os.path.join(
        C.RESULTS,
        "bag_inseason" if args.season == "in" else "testing_trials/bag",
        "cache",
    )
    shares = {}
    for y in R.YEARS:
        fold = pd.read_parquet(os.path.join(cache, f"fold_{y}.parquet"))
        train, held = R.split(fold, y, keys)
        train, _ = T.prep_fold(
            {"year": y, "train": train, "heldout": held}, num, target, cat
        )
        m = cb.CatBoostRegressor(
            loss_function="RMSE",
            cat_features=cat,
            random_seed=1,
            thread_count=args.threads,
            logging_level="Silent",
            allow_writing_files=False,
            **params,
        )
        m.fit(train[num + cat], train[target].to_numpy())
        imp = pd.Series(m.get_feature_importance(), index=num + cat)
        shares[y] = imp / imp.sum()
        print("fold", y, flush=True)
    mat = pd.DataFrame(shares)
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
    print(g.round(3).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
