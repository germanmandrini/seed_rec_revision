"""Build the bag's fold features, test for leakage and score the validation candidates.

The bag is 400 regularised linear scorers, combined as the mean of the
within-trial standardised scores. Seed 2026 reproduces the described model; seeds 1-20
redraw the 400 members, for the spread across random draws (as the 20 seeds of the
other models). Only validation candidate rows are predicted.

Leakage test, per held-out year: scramble that year's yields, rebuild the features,
refit members; the held-out scores must not change.

--season in adds the observed M0-M4 weather and the weather-similarity features
(bag_model.feature_list); the random settings keep the same ranges.

Outputs (never overwritten), results/bag/ (pre) or results/bag_inseason/ (in):
  cache/fold_<year>.parquet     features of every row for the fold
  preds/seed_<s>.parquet        validation candidates: key + pred
  leakage_test.json

Usage: python bag/bag_run.py --workers 16 [--season in]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import bag_model as B  # noqa: E402

OUT = os.path.join(C.RESULTS, "bag")
CACHE = os.path.join(OUT, "cache")
PREDS = os.path.join(OUT, "preds")
YEARS = [2021, 2022, 2023, 2024, 2025]
KEY = C.TRIAL_KEY + ["product_brand"]
SEEDS = [2026] + list(range(1, 21))  # 2026 = the described bag
MEMBERS = 400
LEAK_MEMBERS = 12
TARGET_COLS = ["yield_kg_ha", "yield_gap", "yield_rel", "yield_pct"]

# shared with forked workers
DATA = None
FOLDS = {}


def build_features(df, year):
    d = B.F3.fold_features3(
        B.F2.fold_features2(B.F.fold_features(df, year), year), year
    )
    d["product_brand"] = d["product_brand"].astype(str)
    return d


def split(d, year, val_keys):
    """(training rows, held-out validation rows) of a fold, as harness.load_folds."""
    d = B.clean(d)
    d["blend_base"] = d[["z_h2h", "z_mz_adapt", "z_mm_gs"]].mean(axis=1).fillna(0)
    train = d[(d["year"] != year) & d["scenario"].notna()]
    train = train.sort_values(["id_trial", "year"], kind="stable")
    held = val_keys.loc[val_keys["year"] == year].merge(
        d[d["year"] == year], on=KEY, how="left", validate="1:1"
    )
    assert held["yield_kg_ha"].notna().all()
    return train.reset_index(drop=True), held


def feature_job(year):
    build_features(DATA, year).to_parquet(
        os.path.join(CACHE, f"fold_{year}.parquet"), index=False
    )
    print("features", year, flush=True)


def member_job(job):
    season, seed, i, year = job
    train, held = FOLDS[year]
    return B.fit_predict(B.member(season, i, seed), train, held, year)


def leak_job(job):
    """Both builds use float64 targets, so only the scrambled values differ (float32
    against float64 alone moves member scores by up to about 0.01)."""
    season, year, val_keys = job
    df = DATA.copy()
    cols = [c for c in TARGET_COLS if c in df]
    df[cols] = df[cols].astype("float64")
    bad = df.copy()
    rows = bad["year"] == year
    rng = np.random.default_rng(0)
    for c in cols:
        bad.loc[rows, c] = rng.permutation(bad.loc[rows, c].to_numpy()) * 1.7
    good_fold, bad_fold = [
        split(build_features(d, year), year, val_keys) for d in (df, bad)
    ]
    worst = 0.0
    for i in range(LEAK_MEMBERS):
        cfg = B.member(season, i)
        diff = B.fit_predict(cfg, *bad_fold, year) - B.fit_predict(
            cfg, *good_fold, year
        )
        worst = max(worst, float(np.abs(diff).max()))
    print(f"leakage test {year}: largest score change {worst:.2e}", flush=True)
    return year, worst


def standardise_within_trial(pred, code):
    size = np.bincount(code)
    mean = np.bincount(code, weights=pred) / size
    c = pred - mean[code]
    sd = np.sqrt(np.bincount(code, weights=c * c) / size)
    return c / np.where(sd > 1e-9, sd, 1.0)[code]


def main():
    global DATA, OUT, CACHE, PREDS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--season", choices=["pre", "in"], default="pre")
    args = ap.parse_args()
    if args.season == "in":
        OUT = os.path.join(C.RESULTS, "bag_inseason")
        CACHE, PREDS = os.path.join(OUT, "cache"), os.path.join(OUT, "preds")
    assert not os.path.exists(OUT), f"exists, not overwriting: {OUT}"
    os.makedirs(CACHE)
    os.makedirs(PREDS)
    ctx = get_context("fork")

    df, val_pool, _ = C.load_data(verbose=False)
    DATA = B.F.add_season_weather(df)
    val_keys = val_pool[KEY].astype({"product_brand": str}).reset_index(drop=True)

    t0 = time.time()
    with ctx.Pool(len(YEARS)) as p:
        p.map(feature_job, YEARS)
    for year in YEARS:
        d = pd.read_parquet(os.path.join(CACHE, f"fold_{year}.parquet"))
        FOLDS[year] = split(d, year, val_keys)
    print(f"features ready ({time.time() - t0:.0f}s)", flush=True)

    with ctx.Pool(len(YEARS)) as p:
        leak = dict(p.map(leak_job, [(args.season, y, val_keys) for y in YEARS]))
    with open(os.path.join(OUT, "leakage_test.json"), "w") as fh:
        json.dump(leak, fh)
    assert max(leak.values()) < 1e-4, "held-out yields reach the predictions"

    held = pd.concat([FOLDS[y][1][KEY] for y in YEARS], ignore_index=True)
    code = pd.factorize(held["id_trial"])[0]
    with ctx.Pool(args.workers) as p:
        for seed in SEEDS:
            t0 = time.time()
            jobs = [(args.season, seed, i, y) for i in range(MEMBERS) for y in YEARS]
            out = p.map(member_job, jobs, chunksize=5)
            total = np.zeros(len(held))
            for i in range(MEMBERS):
                pred = np.concatenate(out[i * len(YEARS) : (i + 1) * len(YEARS)])
                total += standardise_within_trial(pred, code)
            held.assign(pred=total / MEMBERS).to_parquet(
                os.path.join(PREDS, f"seed_{seed}.parquet"), index=False
            )
            print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
