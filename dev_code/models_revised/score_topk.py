"""Top-1 and top-5 yield of every model on the 295 validation trials.

Models: HRB, every study with 20 seed files (ensemble = mean within-trial percentile
rank of seeds 1-20), BLUP (results/blup/) and the linear bag (results/bag/preds/,
seed 2026). Same candidates for all. Top-k = mean observed yield of the k highest
ranked candidates of a trial (ties: first row); delta = model minus HRB, averaged over
trials.

Output (never overwritten): reports/tables/validation_topk.csv

Usage: python score_topk.py
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

KEY = C.TRIAL_KEY + ["product_brand"]
OUT = os.path.join(C.TABLES, "validation_topk.csv")
SEEDS = range(1, 21)


def main():
    assert not os.path.exists(OUT), f"exists, not overwriting: {OUT}"
    df, val_pool, _ = C.load_data(verbose=False)
    folds = C.build_folds(df, val_pool)
    cand = pd.concat([f["heldout"] for f in folds])[
        KEY + ["yield_kg_ha", "gh_scn_mean_yield_kg_ha"]
    ].reset_index(drop=True)
    trial = cand.groupby(C.TRIAL_KEY, sort=False).ngroup().to_numpy()
    y = cand["yield_kg_ha"].to_numpy(float)
    n_trials = trial.max() + 1

    def topk(score, k):
        order = np.lexsort((-score, trial))  # stable: ties keep the row order
        t = trial[order]
        start = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
        pos = np.arange(len(t)) - start[t]
        sel = pos < k
        return np.bincount(t[sel], weights=y[order][sel], minlength=n_trials) / k

    def pct_rank(pred):
        return pd.Series(pred).groupby(trial).rank(pct=True).to_numpy()

    def load(path):
        p = pd.read_parquet(path, columns=KEY + ["pred"])
        m = cand[KEY].merge(p, on=KEY, how="left", validate="1:1")
        assert m["pred"].notna().all() and len(p) == len(cand), path
        return m["pred"].to_numpy(float)

    scores = {"HRB": cand["gh_scn_mean_yield_kg_ha"].to_numpy(float)}
    seeds = os.path.join(C.RESULTS, "seeds")
    for f in sorted(
        glob.glob(os.path.join(seeds, "**", "seed_1.parquet"), recursive=True)
    ):
        d = os.path.dirname(f)
        files = [os.path.join(d, f"seed_{s}.parquet") for s in SEEDS]
        if all(os.path.exists(x) for x in files):
            ranks = np.mean([pct_rank(load(x)) for x in files], axis=0)
            scores[os.path.relpath(d, seeds)] = np.round(ranks, 10)
    for name, f in [
        ("BLUP", os.path.join(C.RESULTS, "blup", "scores.parquet")),
        ("linear bag", os.path.join(C.RESULTS, "bag", "preds", "seed_2026.parquet")),
    ]:
        if os.path.exists(f):
            scores[name] = load(f)

    hrb = {k: topk(scores["HRB"], k) for k in (1, 5)}
    rows = []
    for name, s in scores.items():
        row = {"model": name}
        for k in (1, 5):
            v = topk(s, k)
            row[f"top{k}_yield"] = v.mean()
            row[f"top{k}_delta"] = (v - hrb[k]).mean()
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("top1_yield", ascending=False)
    os.makedirs(C.TABLES, exist_ok=True)
    out.round(1).to_csv(OUT, index=False)
    print(f"{len(out)} models, {n_trials} trials -> {OUT}")
    print(
        out[out["model"].isin(["HRB", "BLUP", "linear bag"])]
        .round(1)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
