"""Downside in unfavorable trials on the 295 VALIDATION trials: selected pre-season system vs HRB vs a stable pick.

Recommendations per trial: AI (CatBoost, rich set, pre-season; 20-seed ensemble), HRB, and "stable"
(the candidate with the lowest leak-free history stability measure gh_sd_resid, ties broken by the
HRB score). Trials are grouped ex post by the mean yield of their candidates (lowest third =
unfavorable, lowest 10%) and by year. Nothing is trained; the testing trials are not used.

Output (never overwritten): reports/tables/validation_stability_<tag>.csv
Usage: python stability_validation.py --tag 1
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import common as C
import compare_models as M


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, f"validation_stability_{args.tag}.csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = M.Data()
    folder = os.path.join(C.RESULTS, "bag_features", "CatBoost__yield_gap", "seeds")
    ai = np.mean([D.load(f) for f in M.seed_files(folder)], axis=0)
    sd = []
    for y in sorted(D.cand["year"].unique()):
        f = pd.read_parquet(
            os.path.join(
                C.RESULTS, "testing_trials", "bag", "cache", f"fold_{y}.parquet"
            ),
            columns=M.KEY + ["gh_sd_resid"],
        )
        sd.append(f[f["year"] == y])
    sd = pd.concat(sd).drop_duplicates(M.KEY)
    s = D.cand[M.KEY].merge(sd[M.KEY + ["gh_sd_resid"]], on=M.KEY, how="left")
    print("missing sd:", int(s["gh_sd_resid"].isna().sum()), "of", len(s))
    stable = -s["gh_sd_resid"].fillna(s["gh_sd_resid"].max()).to_numpy() + 1e-9 * D.hrb
    mt = {
        k: D.trial_metrics(v)["top1"]
        for k, v in (("ai", ai), ("hrb", D.hrb), ("stable", stable))
    }
    first = np.array([idx[0] for idx in D.rows])
    T = pd.DataFrame(
        dict(
            year=D.cand["year"].to_numpy()[first],
            mean_yield=[D.y[idx].mean() for idx in D.rows],
            **mt,
        )
    )
    q1, q10 = T["mean_yield"].quantile([1 / 3, 0.10])
    groups = {
        "all trials": T,
        "lowest third (unfavorable)": T[T["mean_yield"] <= q1],
        "lowest 10%": T[T["mean_yield"] <= q10],
        "highest two thirds": T[T["mean_yield"] > q1],
    }
    for y, g in T.groupby("year"):
        groups[f"year {y}"] = g
    res = pd.DataFrame(
        [
            dict(
                group=k,
                n_trials=len(g),
                hrb=g["hrb"].mean(),
                ai=g["ai"].mean(),
                stable=g["stable"].mean(),
                ai_minus_hrb=(g["ai"] - g["hrb"]).mean(),
                stable_minus_hrb=(g["stable"] - g["hrb"]).mean(),
                ai_wins=int((g["ai"] > g["hrb"]).sum()),
                ai_losses=int((g["ai"] < g["hrb"]).sum()),
            )
            for k, g in groups.items()
        ]
    )
    res.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(res.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
