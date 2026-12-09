"""Second feature set, added to the cached folds (writes cache2; cache is unchanged).

Same leakage rule as features.fold_features: for held-out year T, rows of T use all other
years, training rows of year y use years other than {y, T}.

  h2h*     head-to-head: margin of a candidate over the other seen genotypes of its
           trial, from past trials where both were grown (z-scored within trial)
  mz*, mn* mixed models fitted to within-trial z-scores / normal scores
  near_*   genotype deviation in past trials near the target (distance kernels)
  loc_*    genotype deviation at the same location in other years
  rec*     recency-weighted deviation; vintage and recency of the genotype
  blup_*   shrunk percentile within scenario and within GDM region

Usage: python features2.py build
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mixed import MixedModel  # noqa: E402

MIXED2 = {
    "mz_g": {"y": "z", "lam_t": 1.0, "lam_g": 2.0},
    "mz_gs": {"y": "z", "lam_t": 1.0, "lam_g": 2.0, "lam_gs": 10.0},
    "mz_adapt": {
        "y": "z",
        "lam_t": 1.0,
        "lam_g": 3.0,
        "lam_gs": 20.0,
        "lam_gy": 15.0,
        "slopes": {"lat": 40.0, "doy": 80.0, "soil": 60.0},
        "rm_terms": True,
    },
    "mn_gs": {"y": "ns", "lam_t": 1.0, "lam_g": 3.0, "lam_gs": 15.0},
    "mm_light": {"lam_t": 1.0, "lam_g": 1.0, "lam_gs": 20.0, "lam_gy": 20.0},
}
H2H = ["h2h", "h2h_scn", "h2h_near", "h2h_rec"]
NEAR = ["near_50", "near_150", "near_400"]
OTHER = [
    "loc_dev",
    "loc_n",
    "rec_1",
    "rec_3",
    "v_first",
    "v_last",
    "v_age",
    "blup_scn_pct",
    "blup_reg_pct",
]
NEW = list(MIXED2) + H2H + NEAR + OTHER
RELATIVE2 = list(MIXED2) + H2H + NEAR + ["loc_dev", "rec_1", "rec_3", "v_first"]


def standardise(src):
    g = src.groupby("id_trial")["yield_kg_ha"]
    sd = g.transform("std")
    z = (src["yield_kg_ha"] - g.transform("mean")) / sd.where(sd > 0, 1.0)
    size = g.transform("size")
    return src.assign(
        dev=src["yield_kg_ha"] - g.transform("mean"),
        z=z.fillna(0.0),
        ns=ndtri((g.rank() - 0.5) / size),
        pct=g.rank(pct=True),
    )


def _km(lat1, lon1, lat2, lon2):
    x = (lon1 - lon2) * np.cos(np.radians((lat1 + lat2) / 2))
    return 111.2 * np.sqrt(x**2 + (lat1 - lat2) ** 2)


def _head_to_head(rows, s, row_year, k=3.0):
    genos = pd.Index(s["product_brand"].unique())
    trials = pd.Index(s["id_trial"].unique())
    i = genos.get_indexer(s["product_brand"])
    j = trials.get_indexer(s["id_trial"])
    shape = (len(genos), len(trials))
    Z = sparse.csr_matrix((s["z"].to_numpy(), (i, j)), shape=shape)
    P = sparse.csr_matrix((np.ones(len(s)), (i, j)), shape=shape)
    info = s.drop_duplicates("id_trial").set_index("id_trial").loc[trials]
    lat, lon = info["lat"].to_numpy(), info["lon"].to_numpy()
    scn, year = info["scenario"].to_numpy(), info["year"].to_numpy()

    out = {n: np.zeros(len(rows)) for n in H2H}
    seen = rows["seen"].to_numpy() == 1
    geno_code = genos.get_indexer(rows["product_brand"])
    lat_r, lon_r = rows["lat"].to_numpy(), rows["lon"].to_numpy()
    scn_r = rows["scenario"].to_numpy()
    for idx in rows.groupby("id_trial").indices.values():
        have = idx[geno_code[idx] >= 0]
        opp = have[seen[have]]  # opponents: the seen genotypes of this trial
        if len(have) == 0 or len(opp) == 0:
            continue
        codes = geno_code[have]
        z = Z[codes].toarray()
        p = P[codes].toarray()
        o = seen[have]
        cols = np.flatnonzero(p[o].sum(axis=0) > 0)
        z, p = z[:, cols], p[:, cols]
        t = idx[0]
        near = np.exp(-0.5 * (_km(lat_r[t], lon_r[t], lat[cols], lon[cols]) / 250) ** 2)
        weight = {
            "h2h": np.ones(len(cols)),
            "h2h_scn": (scn[cols] == scn_r[t]).astype(float),
            "h2h_near": near,
            "h2h_rec": 0.5 ** (np.abs(year[cols] - row_year)),
        }
        for name, w in weight.items():
            po, zo = p[o] * w, z[o] * w
            n = po @ p.T  # (opponents x candidates) weighted shared trials
            margin = po @ z.T - zo @ p.T  # sum of candidate minus opponent
            shrunk = margin / (n + k)
            shrunk[n <= 0] = 0.0
            # a candidate is not its own opponent
            shrunk[np.arange(int(o.sum())), np.flatnonzero(o)] = 0.0
            out[name][have] = shrunk.sum(axis=0) / max(int(o.sum()) - 1, 1)
    return rows.assign(**out)


def _near(rows, s, k=3.0):
    where = s.groupby("product_brand").indices
    lat, lon = s["lat"].to_numpy(), s["lon"].to_numpy()
    z = s["z"].to_numpy()
    lat_r, lon_r = rows["lat"].to_numpy(), rows["lon"].to_numpy()
    out = {n: np.zeros(len(rows)) for n in NEAR}
    for geno, i in rows.groupby("product_brand").indices.items():
        j = where.get(geno)
        if j is None:
            continue
        d = _km(lat_r[i, None], lon_r[i, None], lat[None, j], lon[None, j])
        for name in NEAR:
            w = np.exp(-0.5 * (d / float(name.split("_")[1])) ** 2)
            out[name][i] = (w @ z[j]) / (w.sum(axis=1) + k)
    return rows.assign(**out)


def _simple(rows, s, row_year):
    s = s.copy()
    loc = s.groupby(["product_brand", "id_loc"])["z"].agg(["sum", "size"])
    loc = pd.DataFrame(
        {"loc_dev": loc["sum"] / (loc["size"] + 3), "loc_n": loc["size"]}
    ).reset_index()
    rows = rows.merge(loc, on=["product_brand", "id_loc"], how="left")
    for h in (1, 3):
        s["w"] = 0.5 ** ((s["year"] - row_year).abs() / h)
        s["wz"] = s["w"] * s["z"]
        r = s.groupby("product_brand")[["wz", "w"]].sum()
        rows = rows.merge(
            (r["wz"] / (r["w"] + 3)).rename(f"rec_{h}"),
            left_on="product_brand",
            right_index=True,
            how="left",
        )
    g = s.groupby("product_brand")["year"]
    v = pd.DataFrame({"v_first": g.min(), "v_last": g.max()})
    rows = rows.merge(v, left_on="product_brand", right_index=True, how="left")
    rows["v_age"] = rows["year"] - rows["v_first"]
    for name, key in [("blup_scn_pct", "scenario"), ("blup_reg_pct", "gdm_region")]:
        a = s.groupby(["product_brand", key])["pct"].agg(["sum", "size"])
        a = ((a["sum"] + 15 * 0.5) / (a["size"] + 15)).rename(name).reset_index()
        rows = rows.merge(a, on=["product_brand", key], how="left")
    rows["loc_dev"] = rows["loc_dev"].fillna(0.0)
    rows["loc_n"] = rows["loc_n"].fillna(0.0)
    return rows


def fold_features2(d: pd.DataFrame, test_year) -> pd.DataFrame:
    """Add the second feature set to a cached fold table."""
    d = d.copy()
    d["product_brand"] = d["product_brand"].astype(str)
    parts = []
    for y in sorted(d["year"].unique()):
        rows = d.loc[d["year"] == y].reset_index(drop=True)
        used = [test_year] if y == test_year else [y, test_year]
        src = d.loc[~d["year"].isin(used) & d["scenario"].notna()]
        s = standardise(src)
        for name, spec in MIXED2.items():
            spec = dict(spec)
            column = {"z": "z", "ns": "ns"}.get(spec.pop("y", None))
            data = s.assign(yield_kg_ha=s[column]) if column else s
            m = MixedModel(spec).fit(data, year=y)
            rows[name] = m.predict(rows) - m.y0
        rows = _head_to_head(rows, s, y)
        rows = _near(rows, s)
        rows = _simple(rows, s, y)
        parts.append(rows)
    out = pd.concat(parts, ignore_index=True)
    seen = out["seen"] == 1
    stats = out.loc[seen].groupby("id_trial")[RELATIVE2].agg(["mean", "std"])
    for f in RELATIVE2:
        mu = out["id_trial"].map(stats[(f, "mean")])
        sd = out["id_trial"].map(stats[(f, "std")])
        out[f"rel_{f}"] = out[f] - mu
        out[f"z_{f}"] = (out[f] - mu) / sd.where(sd > 1e-6, np.nan)
    return out
