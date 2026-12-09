"""Breakdowns of the testing results (345 trials) for the manuscript tables and text.

From results/testing_trials/predictions_tidy.parquet (written by score_testing.py):
per scenario x year (yields of HRB, both bags, ex-post Top-1, deltas, headroom, ranking
stability rho_train-test and number of genotypes), per year, per scenario, and the
in-season minus pre-season bag difference with a cluster bootstrap over scenario x year
cells (10,000 draws). No new predictions are made.

rho_train-test (per scenario x year): Spearman correlation between the mean yield of
the genotypes in the training years (all other years, same scenario) and their mean
yield in the testing trials of that scenario and year, over the genotypes seen in both.

Outputs (never overwritten): reports/tables/testing_cells_<tag>.csv,
testing_years_<tag>.csv, testing_scenarios_<tag>.csv, testing_inseason_<tag>.csv
Usage: python testing/testing_breakdown.py --tag 1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

ROOT = os.path.join(C.RESULTS, "testing_trials")
BAGS = {"bag_pre": "Linear bag (pre-season)", "bag_in": "Linear bag (in-season)"}
SELECTED = {"bag_pre": "Selected (pre-season)", "bag_in": "Selected (in-season)"}


def top1_yields(t, names=None):
    """Per trial: yield of the top-ranked genotype for HRB, both bags (20-seed
    ensemble of within-trial percentile ranks) and the ex-post Top-1."""
    key = ["id_trial", "year", "scenario"]
    out = {}
    h = t[t["configuration"] == "HRB"]
    out["hrb"] = (
        h.sort_values("prediction", ascending=False, kind="stable")
        .groupby(key)
        .head(1)
        .set_index("id_trial")["yield_kg_ha"]
    )
    for k, name in (names or BAGS).items():
        d = t[t["configuration"] == name].copy()
        d["r"] = d.groupby(["seed", "id_trial"])["prediction"].rank(pct=True)
        e = (
            d.groupby(["id_trial", "genotype"], sort=False)
            .agg(score=("r", "mean"), y=("yield_kg_ha", "first"))
            .reset_index()
        )
        e["score"] = e["score"].round(10)
        out[k] = (
            e.sort_values("score", ascending=False, kind="stable")
            .groupby("id_trial")
            .head(1)
            .set_index("id_trial")["y"]
        )
    out["top1"] = h.groupby("id_trial")["yield_kg_ha"].max()
    meta = h.groupby("id_trial")[["scenario", "year"]].first()
    return pd.DataFrame(out).join(meta)


def rho_cells(cells, df):
    """rho_train-test and genotype count per scenario x year cell."""
    rows = []
    keys = ["scenario", "product_brand"]
    for (scn, year), _ in cells.groupby(["scenario", "year"]):
        tr = df[(df["scenario"] == scn) & (df["year"] != year)]
        te = df[(df["scenario"] == scn) & (df["year"] == year)]
        te = te[
            te["id_trial"].isin(
                cells[(cells.scenario == scn) & (cells.year == year)].index
            )
        ]
        a = tr.groupby("product_brand")["yield_kg_ha"].mean()
        b = te.groupby("product_brand")["yield_kg_ha"].mean()
        both = a.index.intersection(b.index)
        rho = spearmanr(a[both], b[both])[0] if len(both) > 2 else np.nan
        rows.append((scn, year, rho, len(both)))
    return pd.DataFrame(rows, columns=["scenario", "year", "rho", "n_genotypes"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--selected",
        action="store_true",
        help="use predictions_tidy_selected.parquet (CatBoost on the rich set; columns keep the "
        "names bag_pre and bag_in, which then hold the selected system of each setting)",
    )
    args = ap.parse_args()
    outs = {
        n: os.path.join(C.TABLES, f"testing_{n}_{args.tag}.csv")
        for n in ("cells", "years", "scenarios", "inseason")
    }
    assert not any(os.path.exists(p) for p in outs.values()), "exists"
    tidy = (
        "predictions_tidy_selected.parquet"
        if args.selected
        else "predictions_tidy.parquet"
    )
    t = pd.read_parquet(os.path.join(ROOT, tidy))
    y = top1_yields(t, SELECTED if args.selected else None)
    y["d_pre"], y["d_in"] = y["bag_pre"] - y["hrb"], y["bag_in"] - y["hrb"]
    y["headroom"] = y["top1"] - y["hrb"]
    df, _, _ = C.load_data(verbose=False)
    g = y.groupby(["scenario", "year"])
    cells = g.agg(
        n_trials=("hrb", "size"),
        hrb=("hrb", "mean"),
        bag_pre=("bag_pre", "mean"),
        bag_in=("bag_in", "mean"),
        top1=("top1", "mean"),
    ).reset_index()
    cells["d_pre"] = cells["bag_pre"] - cells["hrb"]
    cells["d_in"] = cells["bag_in"] - cells["hrb"]
    cells["headroom"] = cells["top1"] - cells["hrb"]
    cells = cells.merge(
        rho_cells(y.reset_index().set_index("id_trial"), df), on=["scenario", "year"]
    )
    cells.to_csv(outs["cells"], index=False)
    for name, by in (("years", "year"), ("scenarios", "scenario")):
        s = y.groupby(by).agg(
            n_trials=("hrb", "size"),
            hrb=("hrb", "mean"),
            d_pre=("d_pre", "mean"),
            d_in=("d_in", "mean"),
            headroom=("headroom", "mean"),
            wins_pre=("d_pre", lambda v: int((v > 1e-9).sum())),
            losses_pre=("d_pre", lambda v: int((v < -1e-9).sum())),
        )
        s.reset_index().to_csv(outs[name], index=False)
    # in-season minus pre-season bag: cluster bootstrap over scenario x year cells
    cell = y.groupby(["scenario", "year"]).ngroup().to_numpy()
    n_cells = cell.max() + 1
    cnt = np.bincount(cell, minlength=n_cells).astype(float)
    rng = np.random.default_rng(0)
    w = rng.multinomial(n_cells, np.full(n_cells, 1 / n_cells), size=10_000)
    diff = (y["bag_in"] - y["bag_pre"]).to_numpy()
    boot = (w @ np.bincount(cell, weights=diff, minlength=n_cells)) / (w @ cnt)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pd.DataFrame(
        [dict(diff=diff.mean(), lo=lo, hi=hi, n_trials=len(y), n_cells=int(n_cells))]
    ).to_csv(outs["inseason"], index=False)
    pd.set_option("display.width", 200)
    print(pd.read_csv(outs["years"]).round(1).to_string(index=False))
    print(pd.read_csv(outs["scenarios"]).round(1).to_string(index=False))
    print(pd.read_csv(outs["inseason"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
