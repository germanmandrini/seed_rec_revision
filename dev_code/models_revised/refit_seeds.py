"""Refit the best tuning iteration of one study with other random seeds.

Same features, target and hyperparameters as the study's best iteration (by mean
validation yield); only the model seed changes. Predicts the validation candidate rows
of every held-out year (same columns as tune.py preds).

Output (never overwritten):
  results/seeds/<study path relative to results/>/seed_<s>.parquet

Usage:
  python refit_seeds.py --study-dir <results/.../target> --seeds 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
from catboost import CatBoostError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import models as M  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

SEEDS_ROOT = os.path.join(C.RESULTS, "seeds")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()

    d = os.path.abspath(args.study_dir)
    rel = os.path.relpath(d, C.RESULTS)
    assert not rel.startswith(".."), f"{d} is not under {C.RESULTS}"
    out_dir = os.path.join(SEEDS_ROOT, rel)
    os.makedirs(out_dir, exist_ok=True)
    todo = [
        s
        for s in args.seeds
        if not os.path.exists(os.path.join(out_dir, f"seed_{s}.parquet"))
    ]
    if not todo:
        print(f"all seeds done: {out_dir}")
        return

    info = json.load(open(os.path.join(d, "run_info.json")))
    fam, target = info["family"], info["target"]
    num, cat = info["num_features"], info["cat_features"]
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    best = it.sort_values(["val_yield", "iteration"], ascending=[False, True]).iloc[0]
    params = SU.best_params(d, int(best["iteration"]), fam)
    print(f"{rel}: iter {int(best['iteration'])} val_yield {best['val_yield']:.1f}")
    print(f"params {params}; seeds {todo}; threads {args.threads}", flush=True)

    df, val_pool, hrb_val = C.load_data(verbose=False)
    folds = C.build_folds(df, val_pool, gh_plus=C.gh_level(num))
    crashed = []
    for s in todo:
        t0 = time.time()
        preds = []
        for fold in folds:
            train, heldout = T.prep_fold(fold, num, target, cat)
            train = T.apply_variant(
                train,
                fold["year"],
                info.get("train_filter"),
                info.get("recency_halflife"),
            )
            try:
                heldout["pred"] = M.fit_predict(
                    fam, params, train, heldout, num, target, s, args.threads, cat=cat
                )
            except CatBoostError as e:
                if "LAPACK dposv" not in str(e):
                    raise
                # solver crash: skip this seed only; no file is written for it
                print(f"  seed {s}: SOLVER CRASH in fold {fold['year']}", flush=True)
                crashed.append(s)
                break
            preds.append(
                heldout[
                    C.TRIAL_KEY
                    + ["scenario", "product_brand", "pool", "yield_kg_ha", "pred"]
                ]
            )
        if s in crashed:
            continue
        p = pd.concat(preds, ignore_index=True).assign(seed=s, target=target)
        # write then rename: a killed job never leaves a partial seed file
        final = os.path.join(out_dir, f"seed_{s}.parquet")
        tmp = f"{final}.{os.getpid()}.tmp"
        p.to_parquet(tmp, index=False)
        os.replace(tmp, final)
        val = p[p["pool"] == "validation"]
        rec = C.recommend(val, "pred").merge(hrb_val, on=C.TRIAL_KEY)
        assert len(rec) == len(hrb_val)
        print(
            f"  seed {s}: val_yield {rec['yield_kg_ha'].mean():.1f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    if crashed:
        sys.exit(f"solver crashed for seeds {crashed}: {out_dir}")


if __name__ == "__main__":
    main()
