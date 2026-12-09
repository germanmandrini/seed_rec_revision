"""Shared data, candidate pools, HRB, LOYO folds and leakage-free genotype history.

Terminology: "timing" is the prediction time, `preseason` (no weather of the season) or
`inseason` (adds the observed weather, months M0-M4); FEATURE_SETS, NUM_GROUPS and the
folders under results/ are organised by timing.

Rules implemented here:
  * Same candidate pool for all methods: only *seen* genotypes, per trial.
  * Validation trials: 15-19 seen genotypes -> 295 trials. All scoring uses these.
  * Reserved trials (>= 20 seen genotypes): never predicted or scored here. Their rows
    are ordinary training data for other years.
  * HRB: mean yield per (scenario, genotype, rm) over the other years.
  * Genotype history (GH) is computed inside each LOYO fold: the held-out year T never
    enters GH, for training rows or held-out rows.
  * Dropped columns: vh_* (old GH), sg_* (SoilGrids), nass_*, ndvi_*, ei_kg_ha.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Everything lives inside the repository (results/ and reports/ are ignored by git).
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.environ.get("SEED_REC_RESULTS", os.path.join(REPO, "results"))
REPORTS = os.environ.get("SEED_REC_REPORTS", os.path.join(REPO, "reports"))
TABLES = os.path.join(REPORTS, "tables")
FEATURES = os.path.join(REPO, "results", "data", "features_agg_df.parquet")

HRB_VAL_N, HRB_VAL_MEAN = 295, 4577.3
VAL_N_MIN, VAL_N_MAX = 15, 19
GENO_KEY = ["scenario", "product_brand", "rm"]
TRIAL_KEY = ["id_loc", "id_trial", "year"]

TARGETS = ["yield_kg_ha", "yield_gap", "yield_rel"]
GEO = ["rm", "plant_doy", "lat", "lon"]
SSURGO = ["nccpi3soy", "nccpi3all", "nccpi3corn", "aws0_150", "soc0_20"]
GH = ["gh_scn_mean_yield_kg_ha", "gh_scn_mean_yield_gap"]
# Extended genotype history (see add_gh_for_fold(plus=True)):
# reliability, empirical-Bayes shrunk genotype effects, stability, cross-scenario
# history and location productivity. Only computed when requested.
GH_PLUS = [
    "gh_n_obs",
    "gh_n_years",
    "gh_eb_yield_gap",
    "gh_eb_resid",
    "gh_sd_resid",
    "gh_fw_slope",
    "gh_all_eb_resid",
    "gh_loc_mean_yield",
]
# Second extension of genotype history (add_gh_for_fold(plus=2), on top of GH_PLUS):
#   gh_fw_slope_eb     Finlay-Wilkinson slope shrunk toward 1 (empirical Bayes)
#   gh_rmband_resid    scenario performance of all genotypes within +-0.3 RM
#   gh_simenv_eb_resid genotype effect in environments of the same productivity
#                      tercile as the target location (location history)
#   gh_recent_resid    genotype effect, years weighted 0.5^|year - row year|
GH_PLUS2 = [
    "gh_fw_slope_eb",
    "gh_rmband_resid",
    "gh_simenv_eb_resid",
    "gh_recent_resid",
]
# Extra targets outside the factorial: within-trial percentile of yield.
EXTRA_TARGETS = ["yield_pct"]
WEATHER_VARS = ["prcp", "tmean", "tmin", "tmax", "vpdmin", "vpdmax"]
WEATHER = [f"{v}_M{i}" for v in WEATHER_VARS for i in range(5)]
CAT = ["product_brand", "scenario"]
FEATURE_SETS = {
    "preseason": GEO + SSURGO + GH,
    "inseason": GEO + SSURGO + WEATHER + GH,
}
# Stage-2 full factorial (feature groups). The last numeric group of each season and
# "brand_scn" reproduce FEATURE_SETS / CAT exactly (same columns, same order), so the
# stage-1 studies are those cells of the factorial.
NUM_GROUPS = {
    "preseason": {
        "geo": GEO,
        "geo+SSURGO": GEO + SSURGO,
        "geo+GH": GEO + GH,
        "geo+SSURGO+GH": GEO + SSURGO + GH,
    },
    "inseason": {
        "geo+weather": GEO + WEATHER,
        "geo+SSURGO+weather": GEO + SSURGO + WEATHER,
        "geo+weather+GH": GEO + WEATHER + GH,
        "geo+SSURGO+weather+GH": GEO + SSURGO + WEATHER + GH,
    },
}
# Extra numeric groups outside the stage-2 factorial (kept separate so that
# submit_factorial.sh does not enumerate them).
EXTRA_NUM_GROUPS = {
    "preseason": {
        "geo+SSURGO+GH+GHplus": GEO + SSURGO + GH + GH_PLUS,
        "geo+SSURGO+GH+GHplus2": GEO + SSURGO + GH + GH_PLUS + GH_PLUS2,
    },
    "inseason": {
        "geo+SSURGO+weather+GH+GHplus": GEO + SSURGO + WEATHER + GH + GH_PLUS,
        "geo+SSURGO+weather+GH+GHplus2": GEO
        + SSURGO
        + WEATHER
        + GH
        + GH_PLUS
        + GH_PLUS2,
    },
}
STAGE1_NUM_GROUP = {"preseason": "geo+SSURGO+GH", "inseason": "geo+SSURGO+weather+GH"}
# Categorical groups of the original grid (scripts/grid_factorial_*_vhsimple.py):
# genotype always, plus every combination of seed company, trait package, scenario.
CAT_GROUPS = {
    "brand_only": ["product_brand"],
    "brand_name": ["product_brand", "brand_name"],
    "brand_pack": ["product_brand", "pack"],
    "brand_scn": ["product_brand", "scenario"],
    "brand_name_scn": ["product_brand", "brand_name", "scenario"],
    "brand_pack_scn": ["product_brand", "pack", "scenario"],
    "brand_name_pack": ["product_brand", "brand_name", "pack"],
    "brand_name_pack_scn": ["product_brand", "brand_name", "pack", "scenario"],
}
STAGE1_CAT_GROUP = "brand_scn"
for _s in FEATURE_SETS:
    assert NUM_GROUPS[_s][STAGE1_NUM_GROUP[_s]] == FEATURE_SETS[_s]
assert CAT_GROUPS[STAGE1_CAT_GROUP] == CAT

DROP_PREFIXES = ("vh_", "sg_", "nass_", "ndvi_")
DROP_COLS = ["ei_kg_ha", "seen", "scn_selected"]


# --------------------------------------------------------------------------------
# Original logic (copied from dev_code/models/A1_modeling_utils.py, soybeans + loyo)
# --------------------------------------------------------------------------------
def get_seen_combinations(train_df: pd.DataFrame) -> pd.DataFrame:
    """Copy of A1.get_seen_combinations (crop='soybeans', process_type='loyo')."""
    s = (
        train_df.groupby(GENO_KEY, dropna=False)
        .agg(years_cnt=("year", "nunique"), reps_cnt_scenario=("id_trial", "nunique"))
        .reset_index()
    )
    s["reps_cnt_all"] = s.groupby(["product_brand", "rm"], dropna=False)[
        "reps_cnt_scenario"
    ].transform("sum")
    idx_1 = (
        (s["years_cnt"] >= 2)
        & (s["reps_cnt_scenario"] >= 10)
        & (s["reps_cnt_all"] >= 30)
    )
    idx_2 = (
        (s["years_cnt"] == 1)
        & (s["reps_cnt_scenario"] >= 20)
        & (s["reps_cnt_all"] >= 50)
    )
    out = s.loc[idx_1 | idx_2, GENO_KEY].drop_duplicates()
    out["seen"] = 1
    return out


def add_seen_combinations(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of A1.add_seen_combinations: 'seen' per LOYO year from the other years."""
    parts = []
    for year in df["year"].unique():
        idx_train = df["year"] != year
        test = df.loc[~idx_train].drop(columns="seen", errors="ignore")
        test = test.merge(get_seen_combinations(df.loc[idx_train]), how="left")
        test["seen"] = test["seen"].fillna(0)
        parts.append(test)
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(df), "add_seen_combinations changed the row count"
    return out


def seen_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.loc[df["seen"] == 1]
        .groupby(["id_trial", "scenario", "year"])
        .agg(products_nunique=("product_brand", "nunique"))
        .reset_index()
    )


def reserved_trials(preds: pd.DataFrame, product_cnt: int = 20) -> pd.DataFrame:
    """Copy of A1.filter_preds. Reserved trials (>= product_cnt seen genotypes, in
    scenarios with >= 5 such trials over >= 2 years); returns seen rows only."""
    s = seen_counts(preds)
    s = s.loc[s["products_nunique"] >= product_cnt].copy()
    out = preds.merge(s, how="inner")
    scn = (
        s.groupby("scenario")
        .agg(year_nunique=("year", "nunique"), n_trials=("id_trial", "nunique"))
        .reset_index()
    )
    scn = scn.loc[(scn["n_trials"] >= 5) & (scn["year_nunique"] >= 2)]
    out["scn_selected"] = np.where(out["scenario"].isin(scn["scenario"]), 1, 0)
    return out.loc[(out["seen"] == 1) & (out["scn_selected"] == 1)].copy()


def validation_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Seen rows of trials with VAL_N_MIN..VAL_N_MAX seen genotypes (no scenario filter)."""
    s = seen_counts(df)
    s = s.loc[s["products_nunique"].between(VAL_N_MIN, VAL_N_MAX)]
    out = df.merge(s, how="inner")
    return out.loc[out["seen"] == 1].copy()


def hrb_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Ranking of A1.get_benchmark_recommendation_scn_loyo: mean yield_kg_ha per
    (scenario, genotype, rm) over the training years of each LOYO fold."""
    parts = []
    for year in df["year"].unique():
        r = (
            df.loc[df["year"] != year]
            .groupby(GENO_KEY)
            .agg(score=("yield_kg_ha", "mean"))
            .reset_index()
        )
        r["year"] = year
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def recommend(scored: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """Highest-scored candidate per trial (A1 tie handling: stable sort, first row)."""
    assert scored[score_col].notna().all(), "candidates without a score"
    return (
        scored.sort_values(score_col, ascending=False, kind="stable")
        .groupby(TRIAL_KEY)
        .head(1)
    )


# --------------------------------------------------------------------------------
# Data loading and pools
# --------------------------------------------------------------------------------
def load_data(verbose: bool = True):
    """Return (df, val_pool, hrb_val).

    df       : all rows, leaky columns dropped, 'seen' recomputed per LOYO year
    val_pool : seen candidate rows of the 295 validation trials
    hrb_val  : HRB recommendation per trial (TRIAL_KEY + product_hrb, yield_hrb)
    """
    df = pd.read_parquet(FEATURES)
    drop = [c for c in df.columns if c.startswith(DROP_PREFIXES)] + DROP_COLS
    df = df.drop(columns=drop, errors="ignore")
    df = add_seen_combinations(df)

    val_pool = validation_pool(df)
    overlap = set(reserved_trials(df)["id_trial"]) & set(val_pool["id_trial"])
    assert not overlap, f"validation and reserved trials overlap: {len(overlap)}"

    d = val_pool.merge(hrb_ranking(df), on=GENO_KEY + ["year"], how="left")
    hrb_val = recommend(d)[
        TRIAL_KEY + ["scenario", "product_brand", "yield_kg_ha"]
    ].rename(columns={"product_brand": "product_hrb", "yield_kg_ha": "yield_hrb"})
    assert len(hrb_val) == HRB_VAL_N
    assert round(float(hrb_val["yield_hrb"].mean()), 1) == HRB_VAL_MEAN

    if verbose:
        print(
            f"data {df.shape} | validation: {len(hrb_val)} trials, "
            f"HRB {hrb_val['yield_hrb'].mean():.1f}",
            flush=True,
        )
    df["yield_pct"] = df.groupby(TRIAL_KEY)["yield_kg_ha"].rank(pct=True)
    return df, val_pool, hrb_val


# --------------------------------------------------------------------------------
# Genotype history (leakage-free, per LOYO fold)
# --------------------------------------------------------------------------------
def _gh_stats(src: pd.DataFrame) -> pd.DataFrame:
    return (
        src.groupby(GENO_KEY)
        .agg(
            gh_scn_mean_yield_kg_ha=("yield_kg_ha", "mean"),
            gh_scn_mean_yield_gap=("yield_gap", "mean"),
        )
        .reset_index()
    )


def _eb_mean(x: pd.DataFrame, key, col: str, prior: pd.Series | float) -> pd.Series:
    """Empirical-Bayes (method of moments) shrunk group mean of `col` by `key`:
    prior + n / (n + k) * (mean - prior), k = within-group var / between-group var."""
    g = x.groupby(key)[col]
    n, m, v = g.size(), g.mean(), g.var(ddof=1)
    s2_w = float(np.nansum(v * (n - 1)) / max(float((n - 1).sum()), 1.0))
    s2_b = max(float(m.var(ddof=1) - np.mean(s2_w / n)), 1e-6 * max(s2_w, 1e-12))
    k = s2_w / s2_b
    prior = prior.reindex(m.index) if isinstance(prior, pd.Series) else prior
    return prior + n / (n + k) * (m - prior)


def _gh_plus_stats(src: pd.DataFrame):
    """GH_PLUS features from the source years `src` (never the held-out year).

    resid = yield - trial mean (environment-adjusted genotype performance);
    env = trial mean yield (environment index, Finlay-Wilkinson)."""
    tkey = ["id_trial", "year"]
    x = src[GENO_KEY + tkey + ["id_loc", "yield_kg_ha", "yield_gap"]].copy()
    x["env"] = x.groupby(tkey)["yield_kg_ha"].transform("mean")
    x["resid"] = x["yield_kg_ha"] - x["env"]
    g = x.groupby(GENO_KEY)
    out = pd.DataFrame(
        {
            "gh_n_obs": g.size(),
            "gh_n_years": g["year"].nunique(),
            "gh_sd_resid": g["resid"].std(ddof=1),
        }
    )
    scn_gap = x.groupby("scenario")["yield_gap"].mean()
    prior_gap = pd.Series(
        scn_gap.reindex(out.index.get_level_values("scenario")).to_numpy(),
        index=out.index,
    )
    out["gh_eb_yield_gap"] = _eb_mean(x, GENO_KEY, "yield_gap", prior_gap)
    out["gh_eb_resid"] = _eb_mean(x, GENO_KEY, "resid", 0.0)
    # Finlay-Wilkinson slope of yield on the environment index (>= 4 rows)
    x["ee"], x["ey"] = x["env"] ** 2, x["env"] * x["yield_kg_ha"]
    s = g[["env", "yield_kg_ha", "ee", "ey"]].sum()
    n = out["gh_n_obs"]
    var_e = s["ee"] - s["env"] ** 2 / n
    slope = (s["ey"] - s["env"] * s["yield_kg_ha"] / n) / var_e
    out["gh_fw_slope"] = slope.where((n >= 4) & (var_e > 0))
    out = out.reset_index()
    all_eb = _eb_mean(x, "product_brand", "resid", 0.0).rename("gh_all_eb_resid")
    loc = x.groupby(tkey + ["id_loc"])["env"].first().groupby("id_loc").mean()
    return out, all_eb.reset_index(), loc.rename("gh_loc_mean_yield").reset_index()


def _add_gh_plus(rows: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    geno, brand, loc = _gh_plus_stats(src)
    out = rows.drop(columns=GH_PLUS, errors="ignore")
    out = out.merge(geno, on=GENO_KEY, how="left")
    out = out.merge(brand, on="product_brand", how="left")
    out = out.merge(loc, on="id_loc", how="left")
    # no history -> neutral values (count 0, effect 0, slope 1, SD / location = mean)
    out[["gh_n_obs", "gh_n_years"]] = out[["gh_n_obs", "gh_n_years"]].fillna(0)
    out[["gh_eb_resid", "gh_all_eb_resid"]] = out[
        ["gh_eb_resid", "gh_all_eb_resid"]
    ].fillna(0.0)
    out["gh_fw_slope"] = out["gh_fw_slope"].fillna(1.0)
    out["gh_eb_yield_gap"] = out["gh_eb_yield_gap"].fillna(src["yield_gap"].mean())
    out["gh_sd_resid"] = out["gh_sd_resid"].fillna(geno["gh_sd_resid"].median())
    out["gh_loc_mean_yield"] = out["gh_loc_mean_yield"].fillna(
        loc["gh_loc_mean_yield"].mean()
    )
    return out


def _add_gh_plus2(rows: pd.DataFrame, src: pd.DataFrame, row_year) -> pd.DataFrame:
    """GH_PLUS2 from source years `src` for the rows of year `row_year`
    (needs the GH_PLUS columns on `rows`)."""
    tkey = ["id_trial", "year"]
    x = src[GENO_KEY + tkey + ["id_loc", "yield_kg_ha"]].copy()
    x["env"] = x.groupby(tkey)["yield_kg_ha"].transform("mean")
    x["resid"] = x["yield_kg_ha"] - x["env"]
    out = rows.drop(columns=GH_PLUS2, errors="ignore")

    # 1. Finlay-Wilkinson slope with empirical-Bayes shrinkage toward 1
    g = x.assign(ee=x["env"] ** 2, ey=x["env"] * x["yield_kg_ha"])
    g = g.assign(yy=g["yield_kg_ha"] ** 2).groupby(GENO_KEY)
    s = g[["env", "yield_kg_ha", "ee", "ey", "yy"]].sum()
    n = g.size()
    see = s["ee"] - s["env"] ** 2 / n
    sey = s["ey"] - s["env"] * s["yield_kg_ha"] / n
    syy = s["yy"] - s["yield_kg_ha"] ** 2 / n
    ok = (n >= 4) & (see > 0)
    b = (sey / see).where(ok)
    v = ((syy - b * sey).clip(lower=0) / (n - 2) / see).where(ok)
    tau2 = max(float(b.var(ddof=1) - v.mean()), 1e-6)
    fw = (1 + tau2 / (tau2 + v) * (b - 1)).rename("gh_fw_slope_eb").reset_index()
    out = out.merge(fw, on=GENO_KEY, how="left")
    out["gh_fw_slope_eb"] = out["gh_fw_slope_eb"].fillna(1.0)

    # 2. scenario x RM-band performance (all genotypes within +-0.3 RM)
    band = []
    for scn, xs in x.groupby("scenario"):
        xs = xs.sort_values("rm")
        rm, cs = xs["rm"].to_numpy(), np.concatenate([[0], xs["resid"].cumsum()])
        q = out.loc[out["scenario"] == scn, ["rm"]].drop_duplicates()
        lo = np.searchsorted(rm, q["rm"].to_numpy() - 0.3 - 1e-9, side="left")
        hi = np.searchsorted(rm, q["rm"].to_numpy() + 0.3 + 1e-9, side="right")
        cnt = hi - lo
        val = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
        band.append(q.assign(scenario=scn, gh_rmband_resid=val))
    out = out.merge(pd.concat(band), on=["scenario", "rm"], how="left")
    out["gh_rmband_resid"] = out["gh_rmband_resid"].fillna(0.0)

    # 3. genotype effect in same-productivity environments (terciles of trial env)
    tenv = x.groupby(tkey)["env"].first()
    q1, q2 = np.quantile(tenv, [1 / 3, 2 / 3])
    x["terc"] = np.digitize(x["env"], [q1, q2])
    out["terc"] = np.digitize(out["gh_loc_mean_yield"], [q1, q2])
    sim = _eb_mean(x, GENO_KEY + ["terc"], "resid", 0.0).rename("gh_simenv_eb_resid")
    out = out.merge(sim.reset_index(), on=GENO_KEY + ["terc"], how="left")
    out["gh_simenv_eb_resid"] = out["gh_simenv_eb_resid"].fillna(0.0)
    out = out.drop(columns="terc")

    # 4. recency-weighted genotype effect
    x["w"] = 0.5 ** (x["year"] - row_year).abs()
    x["wr"] = x["w"] * x["resid"]
    r = x.groupby(GENO_KEY)[["wr", "w"]].sum()
    rec = (r["wr"] / r["w"]).rename("gh_recent_resid").reset_index()
    out = out.merge(rec, on=GENO_KEY, how="left")
    out["gh_recent_resid"] = out["gh_recent_resid"].fillna(0.0)
    return out


def add_gh_for_fold(df: pd.DataFrame, test_year, plus: int = 0) -> pd.DataFrame:
    """GH for LOYO fold with held-out year T = test_year.

    * rows of year T: stats over all years != T
    * training rows of year y != T: stats over years not in {y, T}
    The held-out year never contributes to any row's GH.
    plus=1 (or True) also adds GH_PLUS; plus=2 adds GH_PLUS and GH_PLUS2.
    """
    parts = []
    for y in df["year"].unique():
        rows = df.loc[df["year"] == y].drop(columns=GH, errors="ignore")
        if y == test_year:
            src = df.loc[df["year"] != test_year]
        else:
            src = df.loc[~df["year"].isin([y, test_year])]
        rows = rows.merge(_gh_stats(src), on=GENO_KEY, how="left")
        if plus:
            rows = _add_gh_plus(rows, src)
        if plus >= 2:
            rows = _add_gh_plus2(rows, src, y)
        parts.append(rows)
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(df), "GH merge changed the row count"
    return out


def gh_level(num) -> int:
    """GH level build_folds needs for the numeric feature list `num`."""
    if any(f in GH_PLUS2 for f in num):
        return 2
    return int(any(f in GH_PLUS for f in num))


def build_folds(df: pd.DataFrame, val_pool: pd.DataFrame, gh_plus: int = 0):
    """One dict per held-out year with GH-augmented train rows and the validation
    candidate rows of that year to predict."""
    pool_keys = val_pool[["id_trial", "product_brand"]].assign(pool="validation")
    folds = []
    for year in sorted(df["year"].unique()):
        d = add_gh_for_fold(df, year, plus=gh_plus)
        train = d.loc[d["year"] != year]
        heldout = d.loc[d["year"] == year].merge(
            pool_keys, on=["id_trial", "product_brand"], how="inner"
        )
        folds.append({"year": year, "train": train, "heldout": heldout})
    return folds
