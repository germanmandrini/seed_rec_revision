"""Build and evaluate the variety recommender, leave one year out.

Members: ridge (alpha 30-1000; target z, percentile, normal score or yield gap) or L2
logistic regression (C 1e-4 to 1e-2; top third or top 5), each on 60% or 80% of the
training trials and 30%, 50% or 80% of the features. The recommendation score is the
mean of the members' within-trial z-scores. No member is selected.

Evaluated with and without the site x variety features, with the same member draws.
Only candidates of validation trials (15-19 seen varieties) are ever predicted.

Usage: python run.py --data <features_agg_df.parquet> --out <new folder> [--workers 16]
       python run.py ... --leak-test      (features only, no model fitted)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402

YEARS = [2021, 2022, 2023, 2024, 2025]
VAL_MIN, VAL_MAX = 15, 19
TRAIN_MIN_CANDIDATES = 6  # smaller trials have no informative top 5
RIDGE_TARGETS = ["z", "pct", "nscore", "gap"]
LOGISTIC_TARGETS = ["top_third", "top5"]
VARIANTS = ["all_features", "no_site_x_variety"]

FOLDS = {}  # shared with forked workers


def targets(rows: pd.DataFrame) -> dict:
    g = rows.groupby("id_trial")["yield_kg_ha"]
    size = g.transform("size")
    rank = g.rank()
    sd = g.transform("std")
    z = (rows["yield_kg_ha"] - g.transform("mean")) / sd.where(sd > 0, 1.0)
    out = {
        "z": z.fillna(0),
        "pct": rank / size,
        "nscore": ndtri((rank - 0.5) / size),
        "gap": rows["yield_gap"],
        "top_third": (rank / size > 2 / 3),
        "top5": (g.rank(ascending=False, method="first") <= 5),
    }
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def training_part(df, year, test):
    excluded = [year, test]
    rows = F.candidate_rows(df, year, excluded)
    size = rows.groupby("id_trial")["product_brand"].transform("size")
    rows = rows[size >= TRAIN_MIN_CANDIDATES].reset_index(drop=True)
    x = F.build(rows, df[~df["year"].isin(excluded)], year)
    return x, rows[["id_trial", "yield_kg_ha", "yield_gap"]]


def heldout_part(df, test):
    rows = F.candidate_rows(df, test, [test])
    size = rows.groupby("id_trial")["product_brand"].transform("size")
    rows = rows[size.between(VAL_MIN, VAL_MAX)].reset_index(drop=True)
    x = F.build(rows, df[df["year"] != test], test)
    bench = df[df["year"] != test].groupby(F.KEY)["yield_kg_ha"].mean()
    rows["benchmark"] = bench.reindex(pd.MultiIndex.from_frame(rows[F.KEY])).to_numpy()
    assert rows["benchmark"].notna().all()
    keep = ["id_loc", "id_trial", "year", "scenario", "product_brand", "rm"]
    return x, rows[keep + ["yield_kg_ha", "benchmark"]]


def build_fold(df, test):
    parts = [training_part(df, y, test) for y in YEARS if y != test]
    x = pd.concat([p[0] for p in parts], ignore_index=True)
    meta = pd.concat([p[1] for p in parts], ignore_index=True)
    held_x, held = heldout_part(df, test)
    assert list(held_x.columns) == list(x.columns)
    return x, meta, held_x, held


def prepare_fold(job):
    df, test = job
    x, meta, held_x, held = build_fold(df, test)
    mean = x.mean()
    sd = x.std().where(lambda s: s > 0, 1.0)

    def scale(a):
        return ((a - mean) / sd).fillna(0).clip(-10, 10).to_numpy(np.float32)

    return test, {
        "columns": list(x.columns),
        "x": scale(x),
        "y": targets(meta),
        "trial": pd.factorize(meta["id_trial"])[0],
        "held_x": scale(held_x),
        "held": held,
    }


def member(seed: int, i: int) -> dict:
    rng = np.random.default_rng([seed, i])
    ridge = bool(rng.integers(2))
    names = RIDGE_TARGETS if ridge else LOGISTIC_TARGETS
    lo, hi = (30, 1000) if ridge else (1e-4, 1e-2)
    return {
        "ridge": ridge,
        "target": names[rng.integers(len(names))],
        "penalty": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        "trial_frac": [0.6, 0.8][rng.integers(2)],
        "feature_frac": [0.3, 0.5, 0.8][rng.integers(3)],
        "draw": int(rng.integers(2**31)),
    }


def fit_member(job):
    seed, i, test, variant = job
    fold, cfg = FOLDS[test], member(seed, i)
    rng = np.random.default_rng(cfg["draw"])
    n = fold["trial"].max() + 1
    trials = rng.choice(n, int(cfg["trial_frac"] * n), replace=False)
    rows = np.isin(fold["trial"], trials)
    cols = np.arange(len(fold["columns"]))
    if variant == "no_site_x_variety":
        cols = cols[[not c.startswith(F.SX) for c in fold["columns"]]]
    cols = rng.choice(cols, int(round(cfg["feature_frac"] * len(cols))), replace=False)
    x = fold["x"][np.ix_(rows, cols)]
    y = fold["y"][cfg["target"]][rows]
    held = fold["held_x"][:, cols]
    if cfg["ridge"]:
        return Ridge(alpha=cfg["penalty"]).fit(x, y).predict(held)
    m = LogisticRegression(C=cfg["penalty"], max_iter=2000).fit(x, y.astype(int))
    return m.decision_function(held)


def within_trial_z(score, code):
    size = np.bincount(code)
    c = score - (np.bincount(code, weights=score) / size)[code]
    sd = np.sqrt(np.bincount(code, weights=c * c) / size)
    return c / np.where(sd > 1e-9, sd, 1.0)[code]


def top_k(held, column, k):
    order = held.sort_values(column, ascending=False, kind="stable")
    return order.groupby("id_trial").head(k).groupby("id_trial")["yield_kg_ha"].mean()


def evaluate(held, draws=10_000):
    info = held.drop_duplicates("id_trial").set_index("id_trial").sort_index()
    delta = {}
    for k in (5, 1):
        base = top_k(held, "benchmark", k)
        for v in VARIANTS:
            delta[v, k] = (top_k(held, v, k) - base).loc[info.index]
        delta["difference", k] = delta[VARIANTS[0], k] - delta[VARIANTS[1], k]
    cluster = pd.factorize(info["id_loc"] + "|" + info["year"].astype(str))[0]
    size = np.bincount(cluster).astype(float)
    n = len(size)
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=draws)
    rows, years = [], []
    for (name, k), d in delta.items():
        boot = (w @ np.bincount(cluster, weights=d.to_numpy())) / (w @ size)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(
            dict(
                model=name,
                k=k,
                delta=d.mean(),
                lo=lo,
                hi=hi,
                trials=len(d),
                wins=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((d < 0).sum()),
            )
        )
        by_year = d.groupby(info["year"]).mean()
        years.append(dict(model=name, k=k, **{str(y): v for y, v in by_year.items()}))
    return pd.DataFrame(rows), pd.DataFrame(years)


def leak_test(df):
    """Scramble the held-out year's yields and rebuild the fold: every training feature,
    training target and held-out feature must be bit-for-bit unchanged."""
    result = {}
    for test in YEARS:
        bad = df.copy()
        rows = bad["year"] == test
        rng = np.random.default_rng(0)
        for c in ["yield_kg_ha", "yield_gap"]:
            values = bad.loc[rows, c].to_numpy()
            bad.loc[rows, c] = (rng.permutation(values) * 1.7).astype(values.dtype)
        a, b = build_fold(df, test), build_fold(bad, test)
        same = a[0].equals(b[0]) and a[1].equals(b[1]) and a[2].equals(b[2])
        result[str(test)] = bool(same)
        print(f"leakage test {test}: {'unchanged' if same else 'CHANGED'}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--members", type=int, default=800)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--leak-test", action="store_true")
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists, not overwriting: {args.out}"
    df = F.load(args.data)
    os.makedirs(args.out)
    if args.leak_test:
        result = leak_test(df)
        with open(os.path.join(args.out, "leakage_test.json"), "w") as fh:
            json.dump(result, fh, indent=2)
        assert all(result.values()), "held-out yields reach the features"
        return

    t0 = time.time()
    ctx = get_context("fork")
    with ctx.Pool(min(args.workers, len(YEARS))) as pool:
        FOLDS.update(dict(pool.map(prepare_fold, [(df, y) for y in YEARS])))
    n_cols = len(FOLDS[YEARS[0]]["columns"])
    n_sx = sum(c.startswith(F.SX) for c in FOLDS[YEARS[0]]["columns"])
    held = pd.concat([FOLDS[y]["held"] for y in YEARS], ignore_index=True)
    code = pd.factorize(held["id_trial"])[0]
    print(
        f"features {n_cols} ({n_sx} site x variety), {time.time() - t0:.0f}s; "
        f"validation trials {code.max() + 1}",
        flush=True,
    )
    with ctx.Pool(args.workers) as pool:
        for variant in VARIANTS:
            jobs = [
                (args.seed, i, y, variant) for i in range(args.members) for y in YEARS
            ]
            out = pool.map(fit_member, jobs, chunksize=2)
            total = np.zeros(len(held))
            for i in range(args.members):
                score = np.concatenate(out[i * len(YEARS) : (i + 1) * len(YEARS)])
                total += within_trial_z(score, code)
            held[variant] = total / args.members
            print(f"{variant} done, {time.time() - t0:.0f}s", flush=True)

    summary, years = evaluate(held)
    held.to_parquet(os.path.join(args.out, "predictions.parquet"), index=False)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    years.to_csv(os.path.join(args.out, "per_year.csv"), index=False)
    with open(os.path.join(args.out, "run_info.json"), "w") as fh:
        info = dict(
            vars(args),
            features=n_cols,
            site_x_variety=n_sx,
            seconds=round(time.time() - t0),
        )
        json.dump(info, fh, indent=2)
    print(summary.round(1).to_string(index=False))
    print(years.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
