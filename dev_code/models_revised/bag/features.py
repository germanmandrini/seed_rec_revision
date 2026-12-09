"""Leakage-free genotype features for one leave-one-year-out fold.

For held-out year T: rows of year T get history from all other years; training rows of
year y get history from years other than {y, T} (as common.add_gh_for_fold). The
held-out year's yields never enter any feature.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C  # noqa: E402
from mixed import MixedModel  # noqa: E402

KEY = C.GENO_KEY
MIXED_FEATURES = {
    "mm_g": {},
    "mm_gs": {"lam_gs": 10.0},
    "mm_gsy": {"lam_gs": 10.0, "lam_gy": 8.0},
    "mm_adapt": {
        "lam_gs": 20.0,
        "lam_gy": 8.0,
        "slopes": {"lat": 30.0, "doy": 30.0, "soil": 30.0},
        "rm_terms": True,
    },
}
ENV_VARS = ["lat", "lon", "plant_doy", "nccpi3soy", "aws0_150"]
ENV_SCALE = np.array([1.5, 3.0, 12.0, 0.15, 6.0])
WEATHER_SUM = {"prcp_season": "prcp", "tmean_season": "tmean", "vpd_season": "vpdmax"}
RELATIVE = [
    "gh_scn_mean_yield_kg_ha",
    "gh_scn_mean_yield_gap",
    "gh_eb_resid",
    "gh_all_eb_resid",
    "gh_recent_resid",
    "mm_g",
    "mm_gs",
    "mm_gsy",
    "mm_adapt",
    "h_pct",
    "h_top3",
    "sim_env",
    "sim_wx",
    "rm",
]


def add_season_weather(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for name, v in WEATHER_SUM.items():
        df[name] = df[[f"{v}_M{i}" for i in range(5)]].mean(axis=1)
    return df


def _within_trial(src):
    """Deviation from the trial mean, percentile and top-third flag within the trial."""
    g = src.groupby("id_trial")["yield_kg_ha"]
    src = src.assign(dev=src["yield_kg_ha"] - g.transform("mean"), pct=g.rank(pct=True))
    src["top3"] = (src["pct"] > 2 / 3).astype(float)
    return src


def _history(rows, src):
    """Shrunk percentile / top-third frequency, spread and counts per genotype."""
    s = _within_trial(src)
    a = s.groupby("product_brand").agg(
        n=("pct", "size"),
        pct=("pct", "sum"),
        top3=("top3", "sum"),
        h_dev_sd=("dev", "std"),
        h_years=("year", "nunique"),
        h_locs=("id_loc", "nunique"),
    )
    k = 15.0
    a["h_pct"] = (a["pct"] + k * 0.5) / (a["n"] + k)
    a["h_top3"] = (a["top3"] + k / 3) / (a["n"] + k)
    a["h_n"] = a["n"]
    rows = rows.merge(
        a[["h_pct", "h_top3", "h_dev_sd", "h_years", "h_locs", "h_n"]],
        left_on="product_brand",
        right_index=True,
        how="left",
    )
    sc = s.groupby(KEY).agg(h_scn_n=("dev", "size"), h_scn_years=("year", "nunique"))
    return rows.merge(sc, left_on=KEY, right_index=True, how="left")


def _similarity(rows, src, mean, columns, scale, name, k=4.0):
    """Genotype deviation averaged over its source plots, weighted by how similar the
    plot's environment is to the target environment; shrunk to 0."""
    s = _within_trial(src)
    xs = (s[columns].fillna(mean[columns]).to_numpy(np.float64)) / scale
    xr = (rows[columns].fillna(mean[columns]).to_numpy(np.float64)) / scale
    dev = s["dev"].to_numpy()
    where = s.groupby("product_brand").indices
    out = np.zeros(len(rows))
    weight = np.zeros(len(rows))
    for geno, i in rows.groupby("product_brand").indices.items():
        j = where.get(geno)
        if j is None:
            continue
        d2 = ((xr[i, None, :] - xs[None, j, :]) ** 2).sum(axis=2)
        w = np.exp(-0.5 * d2)
        total = w.sum(axis=1)
        out[i] = (w @ dev[j]) / (total + k)
        weight[i] = total
    return rows.assign(**{name: out, f"{name}_w": weight})


def fold_features(df: pd.DataFrame, test_year) -> pd.DataFrame:
    """All rows of `df` with features for the fold that holds out `test_year`."""
    d = C.add_gh_for_fold(df, test_year, plus=2)
    mean = df[ENV_VARS + list(WEATHER_SUM)].mean()  # covariates only, no yields
    wx = list(WEATHER_SUM) + ["lat"]
    wx_scale = np.array(
        [df["prcp_season"].std(), df["tmean_season"].std(), df["vpd_season"].std(), 3]
    )
    parts = []
    for y in sorted(d["year"].unique()):
        rows = d.loc[d["year"] == y].copy()
        used = [test_year] if y == test_year else [y, test_year]
        src = d.loc[~d["year"].isin(used)]
        for name, spec in MIXED_FEATURES.items():
            m = MixedModel(spec).fit(src, year=y)
            rows[name] = m.predict(rows) - m.y0
        rows = _history(rows, src)
        rows = _similarity(rows, src, mean, ENV_VARS, ENV_SCALE, "sim_env")
        rows = _similarity(rows, src, mean, wx, wx_scale, "sim_wx")
        parts.append(rows)
    out = pd.concat(parts, ignore_index=True)

    # values relative to the seen genotypes of the same trial
    seen = out["seen"] == 1
    stats = out.loc[seen].groupby("id_trial")[RELATIVE].agg(["mean", "std"])
    for f in RELATIVE:
        mu = out["id_trial"].map(stats[(f, "mean")])
        sd = out["id_trial"].map(stats[(f, "std")])
        out[f"rel_{f}"] = out[f] - mu
        out[f"z_{f}"] = (out[f] - mu) / sd.where(sd > 0, np.nan)
    out["rm_x_lat"] = out["rel_rm"] * out["lat"]
    out["n_candidates"] = out["id_trial"].map(out.loc[seen].groupby("id_trial").size())
    return out
