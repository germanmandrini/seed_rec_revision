"""Multi-environment-trial mixed models solved as sparse mixed model equations.

  y = trial + genotype [+ genotype x scenario + genotype x year
      + genotype slopes on site covariates] [+ RM x site fixed terms] + error

Each random term k has a shrinkage ratio lam_k = var_error / var_k. A candidate's score
is the sum of its repeatable terms (trial and genotype x year are nuisance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

SLOPE_VARS = {
    "lat": "lat",
    "doy": "plant_doy",
    "soil": "nccpi3soy",
    "water": "aws0_150",
    "prcp": "prcp_season",
    "temp": "tmean_season",
    "vpd": "vpd_season",
}


class MixedModel:
    """spec keys (all optional): lam_t, lam_g, lam_gs, lam_gy, slopes {name: lam},
    rm_terms (bool), lam_rm, halflife (years)."""

    def __init__(self, spec: dict):
        self.spec = dict(spec)

    def _rm_matrix(self, d):
        rm = (d["rm"].to_numpy(np.float64) - self.rm0) / 1.0
        cols = [rm, rm**2]
        for v in ["lat", "plant_doy", "nccpi3soy"]:
            z = (d[v].fillna(self.mean[v]).to_numpy(np.float64) - self.mean[v]) / (
                self.sd[v]
            )
            cols.append(rm * z)
        return np.column_stack(cols)

    def _z(self, d, v):
        col = SLOPE_VARS[v]
        x = d[col].fillna(self.mean[col]).to_numpy(np.float64)
        return (x - self.mean[col]) / self.sd[col]

    def fit(self, src: pd.DataFrame, year=None):
        sp = self.spec
        src = src.dropna(subset=["yield_kg_ha", "scenario"])
        if sp.get("y"):  # fit on within-trial z-scores or normal scores
            col = {"z": "z", "ns": "ns"}[sp["y"]]
            if col not in src:
                from features2 import standardise

                src = standardise(src)
            src = src.assign(yield_kg_ha=src[col])
        y = src["yield_kg_ha"].to_numpy(np.float64)
        n = len(y)
        self.y0 = y.mean()
        self.rm0 = src["rm"].mean()
        cols = ["lat", "plant_doy", "nccpi3soy"] + [
            SLOPE_VARS[v] for v in sp.get("slopes", {})
        ]
        self.mean = {c: float(src[c].mean()) for c in set(cols)}
        self.sd = {c: float(src[c].std() + 1e-9) for c in set(cols)}
        w = np.ones(n)
        if sp.get("halflife") and year is not None:
            w = 0.5 ** (np.abs(src["year"].to_numpy() - year) / sp["halflife"])

        blocks, pen, self.terms = [], [], {}
        start = 0

        def add(name, key, values, lam):
            nonlocal start
            code, levels = pd.factorize(key)
            q = len(levels)
            blocks.append(
                sparse.csr_matrix((values, (np.arange(n), code)), shape=(n, q))
            )
            pen.append(np.full(q, lam))
            self.terms[name] = (start, pd.Index(levels))
            start += q

        one = np.ones(n)
        g = src["product_brand"].astype(str)
        add("t", src["id_trial"].astype(str), one, sp.get("lam_t", 0.2))
        add("g", g, one, sp.get("lam_g", 5.0))
        if sp.get("lam_gs"):
            add("gs", g + "|" + src["scenario"].astype(str), one, sp["lam_gs"])
        if sp.get("lam_gy"):
            add("gy", g + "|" + src["year"].astype(str), one, sp["lam_gy"])
        for v, lam in sp.get("slopes", {}).items():
            add(f"slope_{v}", g, self._z(src, v), lam)
        fixed = [np.ones((n, 1))]
        if sp.get("rm_terms"):
            fixed.append(self._rm_matrix(src))
        F = np.column_stack(fixed)
        self.n_fixed = F.shape[1]
        W = sparse.hstack([sparse.csr_matrix(F)] + blocks).tocsr()
        penalty = np.r_[
            0.0, np.full(self.n_fixed - 1, sp.get("lam_rm", 1.0)), np.concatenate(pen)
        ]
        Ww = sparse.diags(w) @ W
        A = (W.T @ Ww + sparse.diags(penalty)).tocsc()
        sol = splu(A, permc_spec="MMD_AT_PLUS_A").solve(Ww.T @ (y - self.y0), trans="N")
        self.fixed = sol[: self.n_fixed]
        self.u = sol[self.n_fixed :]
        return self

    def effect(self, name, key) -> np.ndarray:
        """Effect of each level in `key` (0 for levels not in the training data)."""
        if name not in self.terms:
            return np.zeros(len(key))
        start, levels = self.terms[name]
        i = levels.get_indexer(key)
        return np.where(i >= 0, self.u[start + np.clip(i, 0, None)], 0.0)

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        g = d["product_brand"].astype(str)
        out = self.y0 + self.fixed[0] + self.effect("g", g)
        out = out + self.effect("gs", g + "|" + d["scenario"].astype(str))
        for v in self.spec.get("slopes", {}):
            out = out + self.effect(f"slope_{v}", g) * self._z(d, v)
        if self.spec.get("rm_terms"):
            out = out + self._rm_matrix(d) @ self.fixed[1:]
        return out
