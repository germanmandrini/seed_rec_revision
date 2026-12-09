"""Tune and refit a model family on the linear bag's feature set (validation trials only).

Experiment: the tuned families used only BASE, gSSURGO and the basic GH variables, whereas the
linear bag uses a much richer set of genotype-history features (bag/bag_model.feature_list).
This gives a family the bag's numeric features (default "all3") with the same tuning protocol as
tune.py (Optuna, TPE, 50 iterations, objective = mean yield of the top-ranked genotype over the
295 validation trials, leave-one-year-out) and then refits the best iteration with seeds 1-20.
The fold features are the leak-free ones cached for the bag (pre-season:
results/testing_trials/bag/cache; in-season, --season in: results/bag_inseason/cache, which adds
the observed weather), split exactly as bag_run.split; categorical features are genotype and scenario as in stage 1.
Nothing is predicted or scored on the testing trials.

Output (never overwritten): <out>/ with study.db, tuning_iterations.parquet, run_info.json,
preds/, seeds/seed_<s>.parquet
Usage: python tune_bagfeatures.py --family XGBoost-NDCG --target yield_kg_ha --out <new folder>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from types import SimpleNamespace

import optuna
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bag"))
sys.path.insert(0, os.path.join(HERE, "testing"))
import bag_model as B  # noqa: E402
import bag_run as R  # noqa: E402
import common as C  # noqa: E402
import models as M  # noqa: E402
import pools  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

warnings.filterwarnings("ignore")


def build_folds(season, val_keys):
    if season == "in":  # fold features of the in-season bag (adds observed weather)
        cache = os.path.join(C.RESULTS, "bag_inseason", "cache")
    else:
        cache = os.path.join(C.RESULTS, "testing_trials", "bag", "cache")
    folds = []
    for y in R.YEARS:
        d = pd.read_parquet(os.path.join(cache, f"fold_{y}.parquet"))
        train, held = R.split(d, y, val_keys)
        held = held.assign(pool="validation")
        folds.append({"year": y, "train": train, "heldout": held})
    return folds


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", required=True, choices=M.FAMILIES)
    ap.add_argument("--target", required=True, choices=C.TARGETS + C.EXTRA_TARGETS)
    ap.add_argument("--season", choices=["pre", "in"], default="pre")
    ap.add_argument("--features", default="all3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists, not overwriting: {args.out}"
    os.makedirs(os.path.join(args.out, "preds"))
    os.makedirs(os.path.join(args.out, "seeds"))

    df, val_pool, hrb_val = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, "validation")[pools.KEY]
    val_keys = keys.astype({"product_brand": str}).reset_index(drop=True)
    folds = build_folds(args.season, val_keys)
    num = B.feature_list(args.features, args.season)
    cat = C.CAT
    missing = [c for c in num if c not in folds[0]["train"].columns]
    assert not missing, missing[:5]
    print(
        f"{args.family} on {len(num)} bag features ({args.features}, {args.season})",
        flush=True,
    )

    targs = SimpleNamespace(
        family=args.family,
        target=args.target,
        num=num,
        cat=cat,
        smoke=False,
        seed=42,
        threads=args.threads,
        train_filter=None,
        recency_halflife=None,
    )
    preds_dir = os.path.join(args.out, "preds")
    study = optuna.create_study(
        study_name=f"{args.family}__bagfeatures__{args.target}",
        storage=f"sqlite:///{os.path.join(args.out, 'study.db')}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    study.optimize(
        T.make_objective(targs, folds, hrb_val, len(val_pool), preds_dir),
        n_trials=args.n_iter,
        catch=(T.SolverCrash,),
    )
    rows = [
        {
            "iteration": t.number,
            "val_yield": t.value,
            "val_delta": t.user_attrs.get("val_delta"),
            "target": args.target,
            **{f"hp_{k}": v for k, v in t.params.items()},
        }
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    iters = pd.DataFrame(rows).sort_values("val_yield", ascending=False)
    for c in iters.columns:
        if c.startswith("hp_") and iters[c].dtype == object:
            iters[c] = iters[c].astype(str)
    iters.to_parquet(os.path.join(args.out, "tuning_iterations.parquet"), index=False)
    with open(os.path.join(args.out, "run_info.json"), "w") as fh:
        json.dump(
            dict(
                family=args.family,
                target=args.target,
                season=args.season,
                features=args.features,
                num_features=num,
                cat_features=cat,
                n_iter=args.n_iter,
            ),
            fh,
            indent=2,
        )
    best = iters.iloc[0]
    params = SU.best_params(args.out, int(best["iteration"]), args.family)
    print(
        f"tuned in {(time.time() - t0) / 60:.1f} min; best iteration {int(best['iteration'])} "
        f"val_yield {best['val_yield']:.1f}",
        flush=True,
    )

    for s in args.seeds:
        t1 = time.time()
        out = []
        for fold in folds:
            train, held = T.prep_fold(fold, num, args.target, cat)
            held["pred"] = M.fit_predict(
                args.family,
                params,
                train,
                held,
                num,
                args.target,
                s,
                args.threads,
                cat=cat,
            )
            out.append(
                held[C.TRIAL_KEY + ["scenario", "product_brand", "yield_kg_ha", "pred"]]
            )
        p = pd.concat(out, ignore_index=True).assign(seed=s, target=args.target)
        p.to_parquet(os.path.join(args.out, "seeds", f"seed_{s}.parquet"), index=False)
        print(f"  seed {s} done ({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
