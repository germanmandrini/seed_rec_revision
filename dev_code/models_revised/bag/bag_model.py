"""The linear bag: members, one member's fit, and the harness cleaning step.

Only the linear-model branch of the fitter is used. Description: bag/README.md.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import features as F  # noqa: E402
import features2 as F2  # noqa: E402
import features3 as F3  # noqa: E402

HRB = "gh_scn_mean_yield_kg_ha"
RESIDUAL_BASE = {
    "res_hrb": HRB,
    "res_mm": "mm_gs",
    "res_mz": "z_mz_adapt",
    "res_h2h": "z_h2h",
    "res_blend": "blend_base",
}


def feature_list(name: str, season: str) -> list:
    base = C.GEO + C.SSURGO + C.GH
    gh = base + C.GH_PLUS + C.GH_PLUS2
    hist = ["h_pct", "h_top3", "h_dev_sd", "h_years", "h_locs", "h_n"]
    hist += ["h_scn_n", "h_scn_years", "sim_env", "sim_env_w"]
    mm = [HRB, "gh_scn_mean_yield_gap"] + list(F.MIXED_FEATURES) + hist
    site = ["rm", "plant_doy", "lat", "lon", "nccpi3soy", "aws0_150"]
    rel = [f"{p}_{f}" for p in ("rel", "z") for f in F.RELATIVE if f != "sim_wx"]
    rel += ["h_n", "h_years", "h_scn_n", "h_dev_sd", "n_candidates", "rm_x_lat"]
    core = [
        "rel_gh_scn_mean_yield_kg_ha",
        "rel_mm_g",
        "rel_mm_gs",
        "rel_mm_gsy",
        "rel_mm_adapt",
        "rel_h_pct",
        "rel_sim_env",
        "rel_rm",
        "rm_x_lat",
        "h_n",
        "h_years",
        "h_scn_n",
        "lat",
        "plant_doy",
    ]
    new = F2.NEW + [f"z_{f}" for f in F2.RELATIVE2] + ["blend_base"]
    v2 = [f"{p}_{f}" for p in ("rel", "z") for f in F2.RELATIVE2]
    v2 += ["loc_n", "v_age", "h_n", "h_years", "h_scn_n", "n_candidates", "rm_x_lat"]
    h2h = [f"z_{f}" for f in F2.H2H + ["mz_gs", "mz_adapt", "near_150", "rec_3"]]
    h2h += ["z_mm_gs", "z_mm_g", "z_h_pct", "z_sim_env", "rel_rm", "rm_x_lat"]
    h2h += ["h_n", "h_scn_n", "loc_n", "v_age", "lat"]
    hh = [f"z_{f}" for f in F3.NEW]
    out = {
        "hh": hh + ["z_mm_gs", "z_mz_gs", "rel_rm", "rm_x_lat", "h_n", "lat"],
        "all3": list(dict.fromkeys(gh + mm + rel + new + v2 + hh + site)),
        "v2": v2 + site,
        "h2h": h2h,
        "all2": list(dict.fromkeys(gh + mm + rel + new + v2 + site)),
        "base": base,
        "gh": gh,
        "mm": mm + site,
        "rel": rel + site,
        "core": core,
        "all": list(dict.fromkeys(gh + mm + rel + site)),
    }[name]
    if season == "in":
        out = out + C.WEATHER
        if name not in ("base", "gh", "v2", "h2h", "hh"):
            out = out + ["sim_wx", "rel_sim_wx", "z_sim_wx"]
            out += list(F.WEATHER_SUM)
    return list(dict.fromkeys(out))


def _center(values, groups):
    return values - values.groupby(groups).transform("mean")


def make_target(train: pd.DataFrame, target: str) -> np.ndarray:
    g = train["id_trial"]
    y = train["yield_kg_ha"].astype(np.float64)
    if target in ("yield_kg_ha", "yield_gap", "yield_rel"):
        return train[target].to_numpy(np.float64)
    dev = _center(y, g)
    if target in ("res_mz", "res_h2h", "res_blend"):  # bases on the z-score scale
        sd = y.groupby(g).transform("std")
        z = (dev / sd.where(sd > 0, 1.0)).fillna(0)
        base = train[RESIDUAL_BASE[target]].astype(np.float64).fillna(0.0)
        scale = np.dot(base, z) / (np.dot(base, base) + 1e-9)
        return (z - scale * _center(base, g)).to_numpy()
    if target == "dev":
        return dev.to_numpy()
    if target == "devz":
        sd = y.groupby(g).transform("std")
        return (dev / sd.where(sd > 0, 1.0)).fillna(0).to_numpy()
    rank = y.groupby(g).rank()
    size = y.groupby(g).transform("size")
    if target == "pct":
        return (rank / size).to_numpy()
    if target == "nscore":
        from scipy.special import ndtri

        return ndtri((rank - 0.5) / size).to_numpy()
    if target == "top5":
        return (y.groupby(g).rank(ascending=False, method="first") <= 5).to_numpy(
            np.float64
        )
    if target == "top3":
        return (rank / size > 2 / 3).to_numpy(np.float64)
    base = train[RESIDUAL_BASE[target]].astype(np.float64)
    base = base.fillna(base.groupby(g).transform("mean")).fillna(base.mean())
    return (dev - _center(base, g)).to_numpy()


def training_rows(train: pd.DataFrame, rows: str) -> pd.DataFrame:
    """`seen_min8` keeps the seen rows of trials with at least 8 genotypes (seen or not),
    so a few such trials have very few seen rows."""
    if rows == "seen":
        train = train[train["seen"] == 1]
    size = train.groupby("id_trial")["product_brand"].transform("size")
    if rows == "seen_min8":
        train = train[train["seen"] == 1]
    least = {"min8": 8, "min15": 15, "seen_min8": 8}.get(rows, 2)
    return train[size >= least]


def weights(train: pd.DataFrame, kind: str, year) -> np.ndarray | None:
    if kind == "none":
        return None
    if kind == "trial":
        size = train.groupby("id_trial")["product_brand"].transform("size")
        return (size.mean() / size).to_numpy()
    if kind == "cand":  # trials with many seen genotypes resemble the target pools
        n = train["seen"].groupby(train["id_trial"]).transform("sum")
        return (0.2 + np.minimum(n, 20) / 20).to_numpy(np.float64)
    h = float(kind[3:])
    return (0.5 ** ((train["year"] - year).abs() / h)).to_numpy()


def _matrix(train, held, num, cats, scale=True):
    mean = train[num].mean()
    sd = train[num].std().where(lambda x: x > 0, 1.0) if scale else 1.0
    out = []
    for d in (train, held):
        x = ((d[num].fillna(mean) - (mean if scale else 0)) / sd).fillna(0)
        if scale:
            x = x.clip(-10, 10)
        out.append(x.to_numpy(np.float32))
    return out


def fit_predict(cfg, train, held, year) -> np.ndarray:
    """Scores of one member for the held-out rows (higher = recommend first)."""
    from sklearn import linear_model

    train = training_rows(train, cfg["rows"])
    if cfg.get("bag_trials"):
        rng = np.random.default_rng(cfg.get("bag_seed", 0))
        ids = train["id_trial"].unique()
        keep = rng.choice(ids, int(cfg["bag_trials"] * len(ids)), replace=False)
        train = train[train["id_trial"].isin(keep)]
    num = feature_list(cfg["features"], cfg["season"])
    if cfg.get("feature_frac"):
        rng = np.random.default_rng(cfg.get("feature_seed", 0))
        keep = max(8, int(round(cfg["feature_frac"] * len(num))))
        num = [num[i] for i in sorted(rng.choice(len(num), keep, replace=False))]
    y = make_target(train, cfg["target"])
    assert np.isfinite(y).all(), "non-finite target"
    w = weights(train, cfg.get("weight", "none"), year)
    xa, xb = _matrix(train, held, num, [], scale=True)
    if cfg["loss"] == "ridge":
        m = linear_model.Ridge(**cfg["params"])
        m.fit(xa, y, sample_weight=w)
        return np.asarray(m.predict(xb), np.float64)
    assert cfg["loss"] == "logistic"
    m = linear_model.LogisticRegression(max_iter=2000, **cfg["params"])
    m.fit(xa, (y > 0.5).astype(int), sample_weight=w)
    return np.asarray(m.decision_function(xb), np.float64)


Z_MIN_SD = 1e-6  # a smaller spread within a trial is rounding noise


def clean(d):
    """Infinite values, and z-scores from a (numerically) zero spread, become missing."""
    d = d.replace([np.inf, -np.inf], np.nan)
    z = [c for c in d.columns if c.startswith("z_") and c[2:] in d.columns]
    base = d.loc[d["seen"] == 1].groupby("id_trial")[[c[2:] for c in z]].std()
    for c in z:
        d[c] = d[c].mask(d["id_trial"].map(base[c[2:]]) <= Z_MIN_SD)
    return d


def member(season, i, seed=2026):
    rng = np.random.default_rng([seed, i, season == "in"])

    def pick(values):
        return values[int(rng.integers(len(values)))]

    def logu(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    loss = pick(["ridge", "logistic"])
    # BAG_FEATURES=base: every member uses the compact set (BASE, gSSURGO, GH; + weather in-season)
    # instead of the rich one; the other random draws are unchanged
    features = pick(["all3", "all3", "all2"])
    features = os.environ.get("BAG_FEATURES") or features
    return {
        "model": "linear",
        "season": season,
        "loss": loss,
        "features": features,
        "cats": "none",
        "rows": pick(["seen", "seen_min8"]),
        "weight": pick(["none", "cand", "rec4"]),
        "feature_frac": pick([0.3, 0.5, 0.8]),
        "feature_seed": int(rng.integers(1_000_000)),
        "bag_trials": pick([0.6, 0.8]),
        "bag_seed": int(rng.integers(1_000_000)),
        "seed": i,
        "threads": 4,
        "params": (
            {"alpha": logu(30, 1000)} if loss == "ridge" else {"C": logu(1e-4, 1e-2)}
        ),
        "target": (
            pick(["devz", "pct", "nscore", "yield_gap"])
            if loss == "ridge"
            else pick(["top3", "top5"])
        ),
    }
