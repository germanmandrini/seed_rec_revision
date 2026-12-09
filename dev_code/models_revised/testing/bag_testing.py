"""Linear bag on a chosen pool of trials (validation check or the 345 testing trials).

Re-fits the 400 members of each seed on the fold features (built for every row of each
fold, so testing rows get leak-free features) and predicts the candidates of the chosen pool. The same code and settings
as bag/bag_run.py; only the held-out candidates differ. The held-out year never
enters features or training.

Output (never overwritten): <out>/preds/seed_<s>.parquet (key + pred)
Usage: python testing/bag_testing.py --season pre|in --pool validation|testing
           --out <new folder> [--seeds 1 2 ... 20] [--workers 32]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "bag"))
sys.path.insert(0, HERE)
import bag_run as R  # noqa: E402
import common as C  # noqa: E402
import pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", choices=["pre", "in"], required=True)
    ap.add_argument("--pool", choices=["validation", "testing"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists, not overwriting: {args.out}"
    preds = os.path.join(args.out, "preds")
    os.makedirs(preds)
    cache = os.path.join(args.out, "cache")
    os.makedirs(cache)

    df, val_pool, _ = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, args.pool)[pools.KEY]
    keys = keys.astype({"product_brand": str}).reset_index(drop=True)
    n_trials = keys["id_trial"].nunique()
    print(f"{args.pool}: {n_trials} trials, {len(keys)} candidate rows", flush=True)
    ctx = get_context("fork")
    # fold features of every row (as bag_run.py), then the split for this pool
    R.DATA, R.CACHE = R.B.F.add_season_weather(df), cache
    with ctx.Pool(len(R.YEARS)) as p:
        p.map(R.feature_job, R.YEARS)
    for y in R.YEARS:
        d = pd.read_parquet(os.path.join(cache, f"fold_{y}.parquet"))
        R.FOLDS[y] = R.split(d, y, keys)
    held = pd.concat([R.FOLDS[y][1][R.KEY] for y in R.YEARS], ignore_index=True)
    code = pd.factorize(held["id_trial"])[0]
    with ctx.Pool(args.workers) as p:
        for seed in args.seeds:
            t0 = time.time()
            jobs = [
                (args.season, seed, i, y) for i in range(R.MEMBERS) for y in R.YEARS
            ]
            out = p.map(R.member_job, jobs, chunksize=5)
            total = np.zeros(len(held))
            for i in range(R.MEMBERS):
                pred = np.concatenate(out[i * len(R.YEARS) : (i + 1) * len(R.YEARS)])
                total += R.standardise_within_trial(pred, code)
            held.assign(pred=total / R.MEMBERS).to_parquet(
                os.path.join(preds, f"seed_{seed}.parquet"), index=False
            )
            print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
