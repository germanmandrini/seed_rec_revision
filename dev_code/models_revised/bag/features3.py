"""Head-to-head variants, added to cache2 (writes cache3; earlier caches unchanged).

Same leakage rule as the other feature sets. Margins of a candidate over the other seen
genotypes of its trial, from past trials where both were grown, with
  value   kg deviation (kg) or within-trial percentile (pc)
  weight  all trials, same region, near (100 / 600 km), recent same scenario
  k       shrinkage towards no difference (1 or 10 shared trials)

Usage: python features3.py build
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features2 as F2  # noqa: E402

WEIGHTS = ["all", "reg", "n100", "n600", "recscn"]
NEW = [f"hh_{v}_{w}_k{k}" for v in ("kg", "pc") for w in WEIGHTS for k in (1, 10)]


def variants(rows, s, row_year):
    genos = pd.Index(s["product_brand"].unique())
    trials = pd.Index(s["id_trial"].unique())
    i = genos.get_indexer(s["product_brand"])
    j = trials.get_indexer(s["id_trial"])
    shape = (len(genos), len(trials))
    values = {
        "kg": sparse.csr_matrix((s["dev"].to_numpy() / 100, (i, j)), shape=shape),
        "pc": sparse.csr_matrix((s["pct"].to_numpy() - 0.5, (i, j)), shape=shape),
    }
    P = sparse.csr_matrix((np.ones(len(s)), (i, j)), shape=shape)
    info = s.drop_duplicates("id_trial").set_index("id_trial").loc[trials]
    lat, lon = info["lat"].to_numpy(), info["lon"].to_numpy()
    scn, year = info["scenario"].to_numpy(), info["year"].to_numpy()
    region = info["gdm_region"].to_numpy()

    out = {n: np.zeros(len(rows)) for n in NEW}
    seen = rows["seen"].to_numpy() == 1
    code = genos.get_indexer(rows["product_brand"])
    lat_r, lon_r = rows["lat"].to_numpy(), rows["lon"].to_numpy()
    scn_r, region_r = rows["scenario"].to_numpy(), rows["gdm_region"].to_numpy()
    for idx in rows.groupby("id_trial").indices.values():
        have = idx[code[idx] >= 0]
        o = seen[have]
        if o.sum() == 0:
            continue
        p = P[code[have]].toarray()
        cols = np.flatnonzero(p[o].sum(axis=0) > 0)
        p = p[:, cols]
        t = idx[0]
        d = F2._km(lat_r[t], lon_r[t], lat[cols], lon[cols])
        weight = {
            "all": np.ones(len(cols)),
            "reg": (region[cols] == region_r[t]).astype(float),
            "n100": np.exp(-0.5 * (d / 100) ** 2),
            "n600": np.exp(-0.5 * (d / 600) ** 2),
            "recscn": 0.5 ** (np.abs(year[cols] - row_year)) * (scn[cols] == scn_r[t]),
        }
        own = (np.arange(int(o.sum())), np.flatnonzero(o))
        denom = max(int(o.sum()) - 1, 1)
        for v, M in values.items():
            z = M[code[have]].toarray()[:, cols]
            for w, wt in weight.items():
                po, zo = p[o] * wt, z[o] * wt
                n = po @ p.T
                margin = po @ z.T - zo @ p.T
                for k in (1, 10):
                    shrunk = np.where(n > 0, margin / (n + k), 0.0)
                    shrunk[own] = 0.0
                    out[f"hh_{v}_{w}_k{k}"][have] = shrunk.sum(axis=0) / denom
    return rows.assign(**out)


def fold_features3(d: pd.DataFrame, test_year) -> pd.DataFrame:
    d = d.copy()
    d["product_brand"] = d["product_brand"].astype(str)
    parts = []
    for y in sorted(d["year"].unique()):
        rows = d.loc[d["year"] == y].reset_index(drop=True)
        used = [test_year] if y == test_year else [y, test_year]
        src = d.loc[~d["year"].isin(used) & d["scenario"].notna()]
        parts.append(variants(rows, F2.standardise(src), y))
    out = pd.concat(parts, ignore_index=True)
    seen = out["seen"] == 1
    stats = out.loc[seen].groupby("id_trial")[NEW].agg(["mean", "std"])
    z = {}
    for f in NEW:
        mu = out["id_trial"].map(stats[(f, "mean")])
        sd = out["id_trial"].map(stats[(f, "std")])
        z[f"z_{f}"] = (out[f] - mu) / sd.where(sd > 1e-6, np.nan)
    return pd.concat([out, pd.DataFrame(z, index=out.index)], axis=1)
