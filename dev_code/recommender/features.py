"""Data, candidate rule and features of the variety recommender.

Every feature of a row of year y is computed from `src`, the rows of the years that are
not excluded: {y} for held-out rows, {y, T} for training rows of the fold holding out T.

Choices that the description leaves open are the constants below. They were fixed before
any evaluation and are not to be tuned on the validation trials.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

KEY = ["scenario", "product_brand", "rm"]  # variety history key
DROP_PREFIXES = ("vh_", "sg_", "nass_", "ndvi_")
SOIL = ["nccpi3soy", "nccpi3all", "nccpi3corn", "aws0_150", "soc0_20"]
SITE = ["rm", "plant_doy", "lat", "lon"] + SOIL
ENV = ["lat", "lon", "plant_doy"] + SOIL
SLOPES = ["lat", "plant_doy", "nccpi3soy", "aws0_150", "loc_yield"]
INTERACT = ["lat", "lon", "plant_doy", "nccpi3soy", "aws0_150", "loc_yield"]

SHRINK = 10.0  # pseudo-observations of the shrunk variety means
SHRINK_H2H = 3.0  # pseudo-trials of a head-to-head margin
SHRINK_KERNEL = 5.0
LAMBDA = {"trial": 0.1, "g": 5.0, "gs": 10.0, "gy": 10.0, "slope": 20.0}
SX = "sx_"  # prefix of every site x variety feature


def load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    drop = [c for c in df.columns if c.startswith(DROP_PREFIXES) or c == "ei_kg_ha"]
    df = df.drop(columns=drop + ["seen", "scn_selected"], errors="ignore")
    cols = ["id_loc", "id_trial", "year", "yield_kg_ha", "yield_gap"] + KEY + ENV
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"columns missing from the data: {missing}"
    df = df[list(dict.fromkeys(cols))].copy()
    df = df[df["scenario"].notna()].reset_index(drop=True)
    for c in ["scenario", "product_brand", "id_trial", "id_loc"]:
        df[c] = df[c].astype(str)
    assert not df.duplicated(["id_trial", "product_brand"]).any()
    assert (df.groupby("id_trial")["year"].nunique() == 1).all()
    assert df["yield_kg_ha"].notna().all()
    return df


def seen_keys(src: pd.DataFrame) -> pd.MultiIndex:
    s = src.groupby(KEY, dropna=False).agg(
        years=("year", "nunique"), trials=("id_trial", "nunique")
    )
    total = s.groupby(level=["product_brand", "rm"], dropna=False)["trials"]
    total = total.transform("sum")
    ok = ((s["years"] >= 2) & (s["trials"] >= 10) & (total >= 30)) | (
        (s["years"] == 1) & (s["trials"] >= 20) & (total >= 50)
    )
    return s.index[ok]


def candidate_rows(df, year, excluded) -> pd.DataFrame:
    """Rows of `year` whose variety is seen in the years outside `excluded`."""
    keys = seen_keys(df[~df["year"].isin(excluded)])
    rows = df[df["year"] == year]
    return rows[pd.MultiIndex.from_frame(rows[KEY]).isin(keys)].reset_index(drop=True)


def _km(lat1, lon1, lat2, lon2):
    x = (lon1 - lon2) * np.cos(np.radians((lat1 + lat2) / 2))
    return 111.2 * np.sqrt(x**2 + (lat1 - lat2) ** 2)


def _prepare(src):
    g = src.groupby("id_trial")["yield_kg_ha"]
    sd = g.transform("std")
    dev = src["yield_kg_ha"] - g.transform("mean")
    return src.assign(
        dev=dev,
        z=(dev / sd.where(sd > 0, 1.0)).fillna(0.0),
        pct=g.rank(pct=True) - 0.5,
        trial_mean=g.transform("mean"),
    )


def _location_yield(rows, src):
    t = src.drop_duplicates("id_trial").groupby("id_loc")["trial_mean"].mean()
    return rows["id_loc"].map(t).fillna(src["trial_mean"].mean()).to_numpy(float)


def _shrunk(rows, src, by, value, weight=None):
    w = np.ones(len(src)) if weight is None else weight
    a = src[by].assign(wv=w * src[value].to_numpy(), w=w)
    a = a.groupby(by)[["wv", "w"]].sum()
    mean = a["wv"] / (a["w"] + SHRINK)
    return mean.reindex(pd.MultiIndex.from_frame(rows[by])).fillna(0.0).to_numpy()


def _kernel(rows, src, distance2):
    """Variety's past z-scores, weighted by closeness to the target site, shrunk to 0."""
    where = src.groupby("product_brand").indices
    z = src["z"].to_numpy()
    out = np.zeros(len(rows))
    for variety, i in rows.groupby("product_brand").indices.items():
        j = where.get(variety)
        if j is None:
            continue
        w = np.exp(-0.5 * distance2(i, j))
        out[i] = (w @ z[j]) / (w.sum(axis=1) + SHRINK_KERNEL)
    return out


def _euclid(rows, src, columns, bandwidth):
    mean, sd = src[columns].mean(), src[columns].std().replace(0, 1.0)
    a = ((rows[columns].fillna(mean) - mean) / sd).fillna(0).to_numpy(float)
    b = ((src[columns].fillna(mean) - mean) / sd).fillna(0).to_numpy(float)
    n = len(columns) * bandwidth**2
    return lambda i, j: ((a[i, None, :] - b[None, j, :]) ** 2).sum(axis=2) / n


def _head_to_head(rows, src, year):
    """Mean over the other candidates of a trial of the candidate's shrunk margin in
    past trials where both were grown."""
    varieties = pd.Index(src["product_brand"].unique())
    trials = pd.Index(src["id_trial"].unique())
    i = varieties.get_indexer(src["product_brand"])
    j = trials.get_indexer(src["id_trial"])
    shape = (len(varieties), len(trials))
    P = sparse.csr_matrix((np.ones(len(src)), (i, j)), shape=shape)
    V = {
        v: sparse.csr_matrix((src[v].to_numpy(), (i, j)), shape=shape)
        for v in ["dev", "z"]
    }
    info = src.drop_duplicates("id_trial").set_index("id_trial").loc[trials]
    scn, yr = info["scenario"].to_numpy(), info["year"].to_numpy()
    lat, lon = info["lat"].to_numpy(float), info["lon"].to_numpy(float)

    names = [f"h2h_{v}_{w}" for v in V for w in ["all", "scn", "recent", "near"]]
    out = {n: np.zeros(len(rows)) for n in names}
    code = varieties.get_indexer(rows["product_brand"])
    for idx in rows.groupby("id_trial").indices.values():
        have = idx[code[idx] >= 0]
        if len(have) < 2:
            continue
        p = P[code[have]].toarray()
        cols = np.flatnonzero(p.sum(axis=0) > 0)
        p = p[:, cols]
        first = rows.iloc[have[0]]
        near = np.exp(
            -0.5 * (_km(first["lat"], first["lon"], lat[cols], lon[cols]) / 250) ** 2
        )
        weights = {
            "all": np.ones(len(cols)),
            "scn": (scn[cols] == first["scenario"]).astype(float),
            "recent": 0.5 ** np.abs(yr[cols] - year),
            "near": np.nan_to_num(near),
        }
        values = {v: M[code[have]].toarray()[:, cols] for v, M in V.items()}
        for w_name, w in weights.items():
            shared = (p * w) @ p.T  # [opponent, candidate]
            for v_name, x in values.items():
                margin = (p * w) @ x.T - (x * w) @ p.T  # candidate minus opponent
                m = np.where(shared > 0, margin / (shared + SHRINK_H2H), 0.0)
                np.fill_diagonal(m, 0.0)
                out[f"h2h_{v_name}_{w_name}"][have] = m.sum(axis=0) / (len(have) - 1)
    return out


def _mixed(rows, src, value, slopes):
    """value = trial + variety + variety x scenario + variety x year (+ variety slopes
    on site covariates) + error, solved as ridge-penalised normal equations. Returns
    the repeatable variety terms at the target site."""
    n = len(src)
    y = src[value].to_numpy(float)
    y = y - y.mean()
    blocks, penalty, terms = [], [], {}
    start = 0

    def add(name, key, x, lam):
        nonlocal start
        code, levels = pd.factorize(key)
        blocks.append(
            sparse.csr_matrix((x, (np.arange(n), code)), shape=(n, len(levels)))
        )
        penalty.append(np.full(len(levels), lam))
        terms[name] = (start, pd.Index(levels))
        start += len(levels)

    g = src["product_brand"]
    one = np.ones(n)
    add("trial", src["id_trial"], one, LAMBDA["trial"])
    add("g", g, one, LAMBDA["g"])
    add("gs", g + "|" + src["scenario"], one, LAMBDA["gs"])
    add("gy", g + "|" + src["year"].astype(str), one, LAMBDA["gy"])
    scale = {}
    for c in slopes:
        mean, sd = src[c].mean(), src[c].std() or 1.0
        scale[c] = (mean, sd)
        add(c, g, ((src[c] - mean) / sd).fillna(0).to_numpy(float), LAMBDA["slope"])
    W = sparse.hstack(blocks).tocsr()
    A = (W.T @ W + sparse.diags(np.concatenate(penalty))).tocsc()
    u = spsolve(A, W.T @ y, permc_spec="MMD_AT_PLUS_A")

    def effect(name, key):
        first, levels = terms[name]
        i = levels.get_indexer(key)
        return np.where(i >= 0, u[first + np.maximum(i, 0)], 0.0)

    r = rows["product_brand"]
    out = effect("g", r) + effect("gs", r + "|" + rows["scenario"])
    for c in slopes:
        mean, sd = scale[c]
        out = out + effect(c, r) * ((rows[c] - mean) / sd).fillna(0).to_numpy(float)
    return out


def _relative(f, trial):
    """Each column, its deviation from the trial's candidates and its z-score."""
    g = f.groupby(trial)
    dev = f - g.transform("mean")
    sd = g.transform("std")
    z = dev / sd.where(sd > 1e-9)
    return pd.concat([f, dev.add_prefix("rel_"), z.add_prefix("z_")], axis=1)


def build(rows: pd.DataFrame, src: pd.DataFrame, year: int) -> pd.DataFrame:
    """Features of the candidate `rows` (all of year `year`) from the history `src`.
    The yields of `rows` are never read."""
    rows = rows.drop(columns=["yield_kg_ha", "yield_gap"]).reset_index(drop=True)
    assert year not in set(src["year"]), "history contains the row year"
    src = _prepare(src).reset_index(drop=True)
    rows["loc_yield"] = _location_yield(rows, src)
    src["loc_yield"] = _location_yield(src, src)
    trial = rows["id_trial"]
    key = pd.MultiIndex.from_frame(rows[KEY])

    # --- past performance -------------------------------------------------------
    h = {}
    a = src.groupby(KEY).agg(
        mean_yield=("yield_kg_ha", "mean"),
        mean_gap=("yield_gap", "mean"),
        n=("z", "size"),
        n_years=("year", "nunique"),
    )
    for c in a.columns:
        h[f"scn_{c}"] = a[c].reindex(key).to_numpy(float)
    for v in ["dev", "z", "pct"]:
        h[f"shr_scn_{v}"] = _shrunk(rows, src, KEY, v)
        h[f"shr_all_{v}"] = _shrunk(rows, src, ["product_brand"], v)
    for half in [1, 3]:
        w = 0.5 ** (np.abs(src["year"].to_numpy() - year) / half)
        h[f"recent{half}_z"] = _shrunk(rows, src, ["product_brand"], "z", w)
    span = src.groupby("product_brand")["year"].agg(["min", "max"])
    h["years_since_first"] = year - rows["product_brand"].map(span["min"]).to_numpy(
        float
    )
    h["years_since_last"] = year - rows["product_brand"].map(span["max"]).to_numpy(
        float
    )
    h["same_loc_z"] = _shrunk(rows, src, ["product_brand", "id_loc"], "z")
    h["mixed_kg"] = _mixed(rows, src, "yield_kg_ha", [])
    h["mixed_z"] = _mixed(rows, src, "z", [])
    h.update(_head_to_head(rows, src, year))
    lat_r, lon_r = rows["lat"].to_numpy(float), rows["lon"].to_numpy(float)
    lat_s, lon_s = src["lat"].to_numpy(float), src["lon"].to_numpy(float)
    for km in [100, 300]:
        h[f"near{km}_z"] = _kernel(
            rows,
            src,
            lambda i, j: (_km(lat_r[i, None], lon_r[i, None], lat_s[j], lon_s[j]) / km)
            ** 2,
        )
    h["similar_env_z"] = _kernel(rows, src, _euclid(rows, src, ENV, 0.7))
    history = pd.DataFrame(h, index=rows.index)

    site = rows[SITE].astype(float)
    base = [site, _relative(history, trial)]
    base.append(_relative(rows[["rm"]].astype(float), trial).drop(columns="rm"))

    # --- site x variety ---------------------------------------------------------
    s = {
        "soil_hist_z": _kernel(rows, src, _euclid(rows, src, SOIL, 0.5)),
        "geo_hist_z": _kernel(rows, src, _euclid(rows, src, ["lat", "lon"], 0.5)),
        "date_hist_z": _kernel(rows, src, _euclid(rows, src, ["plant_doy"], 0.5)),
        "slopes_kg": _mixed(rows, src, "yield_kg_ha", SLOPES),
        "slopes_z": _mixed(rows, src, "z", SLOPES),
    }
    sx = [_relative(pd.DataFrame(s, index=rows.index), trial).add_prefix(SX)]
    effects = history[["mixed_kg", "mixed_z", "shr_all_z", "h2h_dev_all", "h2h_z_all"]]
    effects = effects - effects.groupby(trial).transform("mean")
    products = {}
    for c in INTERACT:
        ref = src.drop_duplicates("id_trial")[c]
        x = ((rows[c] - ref.mean()) / (ref.std() or 1.0)).to_numpy(float)
        for e in effects:
            products[f"{SX}{e}_by_{c}"] = effects[e].to_numpy() * x
    sx.append(pd.DataFrame(products, index=rows.index))

    out = pd.concat(base + sx, axis=1).replace([np.inf, -np.inf], np.nan)
    assert not out.columns.duplicated().any()
    return out.astype(np.float32)
