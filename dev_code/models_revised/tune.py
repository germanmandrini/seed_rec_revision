"""Optuna tuning of one model family x feature set x target.

* LOYO: for each held-out year T, train on all rows of the other years (GH computed
  inside the fold, see common.add_gh_for_fold) and predict the validation candidate
  rows of year T.
* Objective: mean realized yield of the top-1 recommendation over the 295 validation
  trials (equivalently mean delta_yield vs HRB).
* Full factorial: the target variable is fixed per study (--target); Optuna tunes
  the hyperparameters only.
* Terminology: "trial" means a field trial. Optuna trials are "tuning iterations".

* Stage 2 (feature-group factorial): --num-group / --cat-group pick one cell of
  common.NUM_GROUPS x common.CAT_GROUPS. Training rows are identical in every cell
  (rows without scenario are always dropped, as in stage 1).

Usage:
  python tune.py --family CatBoostRanker-QueryRMSE --feature-set preseason \
      --target yield_rel --n-iter 50                        # stage 1
  python tune.py ... --num-group geo+GH --cat-group brand_name  # stage 2 cell
  python tune.py ... --smoke     # 1 quick tuning iteration, use with --out-root

Outputs (under $SEED_REC_RESULTS, default <repo>/results; never overwritten unless
--resume):
  stage 1: results/tuning/<family>/<feature_set>/<target>/
  stage 2: results/tuning_factorial/<family>/<feature_set>/<num_group>/<cat_group>/<target>/
  study.db                     Optuna storage (sqlite)
  preds/iter_XXXX.parquet      predictions on validation candidate rows
  tuning_iterations.parquet    params, validation yield / delta, timings
  run_info.json                versions, data checks, settings
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from importlib.metadata import version

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import models as M  # noqa: E402

warnings.filterwarnings("ignore")
_HERE = os.path.dirname(os.path.abspath(__file__))
# common.RESULTS (override with SEED_REC_RESULTS).
RESULTS = os.path.join(C.RESULTS, "tuning")
RESULTS_FACTORIAL = os.path.join(C.RESULTS, "tuning_factorial")


def prep_fold(fold, num, target, cat):
    cats = list(dict.fromkeys(C.CAT + cat))
    cols = list(
        dict.fromkeys(
            C.TRIAL_KEY + ["product_brand", "yield_kg_ha", target] + num + cats
        )
    )
    train = fold["train"].dropna(subset=[target] + cats)[cols].copy()
    heldout = fold["heldout"].copy()
    for c in cats:
        train[c] = train[c].astype(str)
        heldout[c] = heldout[c].astype(str)
    return train, heldout


def apply_variant(train, heldout_year, train_filter=None, recency_halflife=None):
    """Phase C training-data variants (the held-out rows are never changed).
    min15: keep training trials with >= 15 genotypes (rows);
    recency_halflife h: per-trial weight 0.5 ** (|year - held-out year| / h),
    column "_gw" (used by the CatBoost rankers as group weights)."""
    if train_filter == "min15":
        n = train.groupby(["id_trial", "year"])["product_brand"].transform("size")
        train = train.loc[n >= 15].copy()
    if recency_halflife:
        train = train.copy()
        train["_gw"] = 0.5 ** ((train["year"] - heldout_year).abs() / recency_halflife)
    return train


class SolverCrash(Exception):
    """CatBoost's linear solver failed for one setting (seen with YetiRankPairwise).
    The tuning iteration is recorded as failed and the study continues."""


# --------------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------------
def make_objective(args, folds, hrb_val, n_val_rows, preds_dir):
    num, cat = args.num, args.cat

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        target = args.target
        params = M.suggest_params(trial, args.family, args.smoke)
        preds, fit_s = [], []
        for fold in folds:
            train, heldout = prep_fold(fold, num, target, cat)
            train = apply_variant(
                train, fold["year"], args.train_filter, args.recency_halflife
            )
            t1 = time.time()
            try:
                heldout["pred"] = M.fit_predict(
                    args.family,
                    params,
                    train,
                    heldout,
                    num,
                    target,
                    args.seed,
                    args.threads,
                    cat=cat,
                )
            except CatBoostError as e:
                if "LAPACK dposv" not in str(e):
                    raise
                raise SolverCrash(f"fold {fold['year']}: {e}") from e
            fit_s.append(round(time.time() - t1, 1))
            preds.append(
                heldout[
                    C.TRIAL_KEY
                    + ["scenario", "product_brand", "pool", "yield_kg_ha", "pred"]
                ]
            )
        p = pd.concat(preds, ignore_index=True)

        assert p["pred"].notna().all(), "NaN predictions"
        val = p.loc[p["pool"] == "validation"]
        assert len(val) == n_val_rows, f"validation rows {len(val)} != {n_val_rows}"
        rec = C.recommend(val, "pred").merge(hrb_val, on=C.TRIAL_KEY, how="inner")
        assert len(rec) == len(hrb_val)
        val_yield = float(rec["yield_kg_ha"].mean())
        val_delta = float((rec["yield_kg_ha"] - rec["yield_hrb"]).mean())

        p.assign(iteration=trial.number, target=target).to_parquet(
            os.path.join(preds_dir, f"iter_{trial.number:04d}.parquet"), index=False
        )
        trial.set_user_attr("val_delta", val_delta)
        trial.set_user_attr("fit_s_per_fold", fit_s)
        trial.set_user_attr("wall_s", round(time.time() - t0, 1))
        print(
            f"  iter {trial.number:3d} target={target:11s} val_yield={val_yield:7.1f} "
            f"delta={val_delta:+6.1f} wall={time.time() - t0:5.0f}s folds={fit_s} "
            f"params={params}",
            flush=True,
        )
        return val_yield

    return objective


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", required=True, choices=M.FAMILIES)
    ap.add_argument("--feature-set", required=True, choices=list(C.FEATURE_SETS))
    ap.add_argument("--target", required=True, choices=C.TARGETS + C.EXTRA_TARGETS)
    ap.add_argument("--n-iter", type=int, default=50, help="tuning iterations")
    ap.add_argument(
        "--num-group",
        default=None,
        choices=[
            g for d in (C.NUM_GROUPS, C.EXTRA_NUM_GROUPS) for s in d.values() for g in s
        ],
        help="stage 2: numeric feature group (must belong to --feature-set)",
    )
    ap.add_argument(
        "--cat-group",
        default=None,
        choices=list(C.CAT_GROUPS),
        help="stage 2: categorical feature group",
    )
    ap.add_argument(
        "--train-filter", default=None, choices=["min15"], help="phase C variant"
    )
    ap.add_argument(
        "--recency-halflife", type=float, default=None, help="phase C variant (years)"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    ap.add_argument("--resume", action="store_true", help="continue an existing study")
    ap.add_argument(
        "--smoke", action="store_true", help="1 fast tuning iteration (pipeline test)"
    )
    ap.add_argument(
        "--out-root", default=None, help="override output root (smoke tests)"
    )
    args = ap.parse_args()
    if args.smoke:
        args.n_iter = 1
    if args.family in M.INSEASON_ONLY and args.feature_set != "inseason":
        raise SystemExit(f"{args.family} needs the inseason feature set")

    factorial = args.num_group is not None or args.cat_group is not None
    if factorial:
        args.num_group = args.num_group or C.STAGE1_NUM_GROUP[args.feature_set]
        args.cat_group = args.cat_group or C.STAGE1_CAT_GROUP
        groups = {
            **C.NUM_GROUPS[args.feature_set],
            **C.EXTRA_NUM_GROUPS.get(args.feature_set, {}),
        }
        if args.num_group not in groups:
            raise SystemExit(f"{args.num_group} is not a {args.feature_set} group")
        args.num = groups[args.num_group]
        args.cat = C.CAT_GROUPS[args.cat_group]
        root = args.out_root or RESULTS_FACTORIAL
        variant = "".join(
            [
                f"__{args.train_filter}" if args.train_filter else "",
                f"__rec{args.recency_halflife:g}" if args.recency_halflife else "",
            ]
        )
        out_dir = os.path.join(
            root,
            args.family,
            args.feature_set,
            args.num_group,
            args.cat_group,
            args.target + variant,
        )
    else:
        args.num, args.cat = C.FEATURE_SETS[args.feature_set], C.CAT
        root = args.out_root or RESULTS
        out_dir = os.path.join(root, args.family, args.feature_set, args.target)
    preds_dir = os.path.join(out_dir, "preds")
    if os.path.exists(out_dir) and not args.resume:
        raise SystemExit(
            f"Refusing to overwrite existing study: {out_dir} (use --resume)"
        )
    os.makedirs(preds_dir, exist_ok=True)

    t0 = time.time()
    df, val_pool, hrb_val = C.load_data()
    folds = C.build_folds(df, val_pool, gh_plus=C.gh_level(args.num))
    print(
        f"folds built in {time.time() - t0:.0f}s: "
        + ", ".join(
            f"{f['year']}: train={len(f['train'])} heldout={len(f['heldout'])}"
            for f in folds
        ),
        flush=True,
    )

    info = {
        "family": args.family,
        "feature_set": args.feature_set,
        "num_group": args.num_group,
        "cat_group": args.cat_group,
        "num_features": args.num,
        "cat_features": args.cat,
        "target": args.target,
        "train_filter": args.train_filter,
        "recency_halflife": args.recency_halflife,
        "n_iter": args.n_iter,
        "seed": args.seed,
        "threads": args.threads,
        "smoke": args.smoke,
        "n_validation_trials": len(hrb_val),
        "hrb_validation_mean": float(hrb_val["yield_hrb"].mean()),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "versions": {
            m: version(m)
            for m in (
                "pandas",
                "numpy",
                "optuna",
                "catboost",
                "scikit-learn",
                "xgboost",
                "lightgbm",
                "torch",
                "pytorch-tabnet",
            )
        },
    }
    info_name = (
        f"run_info_resume_{os.environ.get('SLURM_JOB_ID', int(time.time()))}.json"
        if args.resume and os.path.exists(os.path.join(out_dir, "run_info.json"))
        else "run_info.json"
    )
    with open(os.path.join(out_dir, info_name), "w") as fh:
        json.dump(info, fh, indent=2, default=str)

    study = optuna.create_study(
        study_name=f"{args.family}__{args.feature_set}__{args.target}",
        storage=f"sqlite:///{os.path.join(out_dir, 'study.db')}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        load_if_exists=args.resume,
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    remaining = args.n_iter - len([t for t in study.trials if t.state.is_finished()])
    print(
        f"running {remaining} tuning iterations "
        f"({args.family}, {args.feature_set}, {args.target})",
        flush=True,
    )
    study.optimize(
        make_objective(args, folds, hrb_val, len(val_pool), preds_dir),
        n_trials=max(remaining, 0),
        catch=(SolverCrash,),
    )
    n_failed = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
    print(f"failed tuning iterations: {n_failed} of {len(study.trials)}", flush=True)

    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append(
            {
                "iteration": t.number,
                "val_yield": t.value,
                "val_delta": t.user_attrs.get("val_delta"),
                "target": args.target,
                "wall_s": t.user_attrs.get("wall_s"),
                "fit_s_per_fold": t.user_attrs.get("fit_s_per_fold"),
                **{f"hp_{k}": v for k, v in t.params.items()},
            }
        )
    iters = pd.DataFrame(rows).sort_values("val_yield", ascending=False)
    # hyperparameters with mixed types (e.g. max_features "sqrt" / 0.5) -> text
    for c in iters.columns:
        if c.startswith("hp_") and iters[c].dtype == object:
            iters[c] = iters[c].astype(str)
    iters.to_parquet(os.path.join(out_dir, "tuning_iterations.parquet"), index=False)
    print("\nTop 5 tuning iterations (validation only):")
    print(iters.head().to_string(index=False))
    print(f"\nTotal wall time {(time.time() - t0) / 60:.1f} min. Output: {out_dir}")


if __name__ == "__main__":
    main()
