"""Refit a sample of stored pre-season tuning iterations and save their predictions.

Sample: one feature cell, the families in FAMILIES, the three targets, and n iterations
per study drawn at random (not by their score). Only validation candidate rows are
predicted (common.build_folds); reserved trials are never predicted.

Output (existing files are kept, never overwritten):
  results/figure2/<run>/preds/<family>__<target>__iter_<i>.parquet
  results/figure2/<run>/log/<family>__<target>__iter_<i>.json   stored and refit delta

Usage:
  python dev_code/figure/refit_iterations.py --run sample1 --targets yield_kg_ha
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402
import models as M  # noqa: E402
import tune as T  # noqa: E402

warnings.filterwarnings("ignore")

NUM_GROUP, CAT_GROUP = "geo+SSURGO+GH", "brand_name_scn"
INT_PARAMS = {
    "iterations",
    "depth",
    "n_estimators",
    "max_depth",
    "num_leaves",
    "min_child_samples",
    "min_samples_leaf",
    "batch_size",
}
FAMILIES = [
    "Ridge",
    "Lasso",
    "ElasticNet",
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLP-128x64",
    "CatBoostRanker-QueryRMSE",
    "MLP-256x128x64",
    "CatBoostRanker-YetiRank",
]


def study_dir(family: str, target: str) -> str:
    return os.path.join(
        C.RESULTS,
        "tuning_factorial",
        family,
        "preseason",
        NUM_GROUP,
        CAT_GROUP,
        target,
    )


def sample_iterations(d: str, n: int, seed: int) -> pd.DataFrame:
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    it = it.sort_values("iteration").reset_index(drop=True)
    pick = np.random.default_rng(seed).choice(len(it), min(n, len(it)), replace=False)
    return it.iloc[np.sort(pick)]


def iteration_params(row: pd.Series, family: str) -> dict:
    """Full settings of one iteration, from its hp_ columns (read only; the copied
    studies have no study.db). Mixed-type columns were stored as text."""
    choices = {}
    for col, value in row.items():
        if not col.startswith("hp_"):
            continue
        name = col[3:]
        if name == "max_depth" and family == "RandomForest":
            value = None if pd.isna(value) or value == "None" else int(float(value))
        elif name == "max_features":
            value = value if value == "sqrt" else float(value)
        elif name in INT_PARAMS:
            value = int(value)
        else:
            value = float(value)
        choices[name] = value
    return M.suggest_params(optuna.trial.FixedTrial(choices), family)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--targets", nargs="+", default=C.TARGETS, choices=C.TARGETS)
    ap.add_argument("--n-iter", type=int, default=5, help="iterations per study")
    ap.add_argument("--sample-seed", type=int, default=1)
    args = ap.parse_args()

    out = os.path.join(C.RESULTS, "figure2", args.run)
    preds_dir, log_dir = os.path.join(out, "preds"), os.path.join(out, "log")
    os.makedirs(preds_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    df, val_pool, hrb_val = C.load_data(verbose=False)
    folds_by_gh = {}
    for family in args.families:
        for target in args.targets:
            d = study_dir(family, target)
            info = json.load(open(os.path.join(d, "run_info.json")))
            num, cat = info["num_features"], info["cat_features"]
            level = C.gh_level(num)
            if level not in folds_by_gh:
                folds_by_gh[level] = C.build_folds(df, val_pool, gh_plus=level)
            for _, row in sample_iterations(
                d, args.n_iter, args.sample_seed
            ).iterrows():
                i = int(row["iteration"])
                name = f"{family}__{target}__iter_{i:04d}"
                path = os.path.join(preds_dir, name + ".parquet")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                params = iteration_params(row, family)
                preds = []
                for fold in folds_by_gh[level]:
                    train, heldout = T.prep_fold(fold, num, target, cat)
                    heldout["pred"] = M.fit_predict(
                        family,
                        params,
                        train,
                        heldout,
                        num,
                        target,
                        info["seed"],
                        info["threads"],
                        cat=cat,
                    )
                    preds.append(
                        heldout[
                            (
                                C.TRIAL_KEY
                                + [
                                    "product_brand",
                                    "pool",
                                    "yield_kg_ha",
                                    target,
                                    "pred",
                                ]
                                if target != "yield_kg_ha"
                                else C.TRIAL_KEY
                                + ["product_brand", "pool", "yield_kg_ha", "pred"]
                            )
                        ]
                    )
                p = pd.concat(preds, ignore_index=True)
                assert (p["pool"] == "validation").all() and len(p) == len(val_pool)
                p = p.assign(obs_target=p[target]).drop(
                    columns=[c for c in [target] if c != "yield_kg_ha"]
                )
                rec = C.recommend(p, "pred").merge(hrb_val, on=C.TRIAL_KEY)
                delta = float((rec["yield_kg_ha"] - rec["yield_hrb"]).mean())
                p.to_parquet(path, index=False)
                log = dict(
                    family=family,
                    target=target,
                    iteration=i,
                    num_group=NUM_GROUP,
                    cat_group=CAT_GROUP,
                    delta_stored=float(row["val_delta"]),
                    delta_refit=delta,
                    seconds=round(time.time() - t0, 1),
                )
                with open(os.path.join(log_dir, name + ".json"), "x") as fh:
                    json.dump(log, fh)
                print(
                    f"{name}: stored {log['delta_stored']:+.1f} refit {delta:+.1f} "
                    f"({log['seconds']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
