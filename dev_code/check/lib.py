"""Independent helpers for the Phase 1 checks.

Deliberately does not import dev_code/models_revised: pools, HRB and top-k are written
again here so that they can be compared with the project code.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(REPO, "results")
SEEDS_DIR = os.path.join(RESULTS, "seeds")
OUT = os.path.join(RESULTS, "check")
REPORTS = os.path.join(REPO, "reports", "check")
TRIAL = ["id_loc", "id_trial", "year"]
KEY = TRIAL + ["product_brand"]
GENO = ["scenario", "product_brand", "rm"]
BAG = "Linear bag"


def save(frame: pd.DataFrame, name: str) -> None:
    """Write a CSV to reports/check/, never overwriting."""
    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, name)
    assert not os.path.exists(path), f"exists, not overwriting: {path}"
    frame.to_csv(path, index=False)
    print(f"  -> {os.path.relpath(path, REPO)} ({len(frame)} rows)")


def load_data():
    """All rows, with 'seen' computed from the other years (own implementation)."""
    cols = KEY + ["scenario", "rm", "yield_kg_ha", "yield_gap", "yield_rel", "seen"]
    df = pd.read_parquet(os.path.join(RESULTS, "data", "features_agg_df.parquet"))
    stored_seen = df["seen"].to_numpy()
    df = df[list(dict.fromkeys(cols))].drop(columns="seen")
    seen = np.zeros(len(df), dtype=int)
    key = pd.MultiIndex.from_frame(df[GENO])
    for year in df["year"].unique():
        other = df[df["year"] != year]
        s = other.groupby(GENO, dropna=False).agg(
            years=("year", "nunique"), n=("id_trial", "nunique")
        )
        total = s.groupby(level=["product_brand", "rm"], dropna=False)["n"].transform(
            "sum"
        )
        ok = ((s["years"] >= 2) & (s["n"] >= 10) & (total >= 30)) | (
            (s["years"] == 1) & (s["n"] >= 20) & (total >= 50)
        )
        rows = (df["year"] == year).to_numpy()
        seen[rows] = key[rows].isin(s.index[ok])
    df["seen"] = seen
    df["seen_stored"] = stored_seen
    return df


def candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Seen rows of trials with 15-19 seen genotypes, in file order, with the HRB score
    (mean yield of the genotype in its scenario over the other years)."""
    n = df[df["scenario"].notna()].groupby(TRIAL)["seen"].sum()
    trials = n[n.between(15, 19)].index
    mask = (df["seen"] == 1) & pd.MultiIndex.from_frame(df[TRIAL]).isin(trials)
    c = df[mask].copy()
    c["hrb"] = np.nan
    for year in c["year"].unique():
        m = df[df["year"] != year].groupby(GENO)["yield_kg_ha"].mean()
        rows = c["year"] == year
        c.loc[rows, "hrb"] = m.reindex(
            pd.MultiIndex.from_frame(c.loc[rows, GENO])
        ).to_numpy()
    return c.sort_values("year", kind="stable").reset_index(drop=True)


class Scorer:
    """Top-k yield per trial. Ties: first row (as the project), or the expected value
    under a random order of the tied candidates."""

    def __init__(self, cand: pd.DataFrame):
        self.cand = cand
        self.key = pd.MultiIndex.from_frame(cand[KEY].astype(str))
        self.code = cand.groupby(TRIAL, sort=False).ngroup().to_numpy()
        self.y = cand["yield_kg_ha"].to_numpy(float)
        self.trials = cand.drop_duplicates(TRIAL)[TRIAL + ["scenario"]].reset_index(
            drop=True
        )
        self.rows = [np.flatnonzero(self.code == t) for t in range(len(self.trials))]

    def align(self, path: str) -> np.ndarray:
        p = pd.read_parquet(path, columns=KEY + ["pred"])
        s = pd.Series(
            p["pred"].to_numpy(float), pd.MultiIndex.from_frame(p[KEY].astype(str))
        )
        assert len(s) == len(self.key) and s.index.is_unique, path
        out = s.reindex(self.key).to_numpy()
        assert np.isfinite(out).all(), path
        return out

    def pct_rank(self, x: np.ndarray) -> np.ndarray:
        return pd.Series(x).groupby(self.code).rank(pct=True).to_numpy()

    def ensemble(self, files) -> np.ndarray:
        return np.round(np.mean([self.pct_rank(self.align(f)) for f in files], 0), 10)

    def topk(self, score: np.ndarray, k: int, ties: str = "first") -> np.ndarray:
        out = np.empty(len(self.rows))
        for t, idx in enumerate(self.rows):
            s, y = score[idx], self.y[idx]
            order = np.argsort(-s, kind="stable")
            if ties == "first":
                out[t] = y[order[:k]].mean()
                continue
            cut = s[order[k - 1]]
            above, tied = s > cut, s == cut
            out[t] = (y[above].sum() + (k - above.sum()) * y[tied].mean()) / k
        return out


def seeded_studies():
    """{study path relative to results/seeds: sorted list of its files}."""
    out = {}
    for f in glob.glob(os.path.join(SEEDS_DIR, "**", "*"), recursive=True):
        if os.path.isfile(f):
            out.setdefault(os.path.relpath(os.path.dirname(f), SEEDS_DIR), []).append(f)
    return {k: sorted(v) for k, v in sorted(out.items())}


def seed_files(study: str):
    return [os.path.join(SEEDS_DIR, study, f"seed_{s}.parquet") for s in range(1, 21)]


def bag_file(seed: int) -> str:
    return os.path.join(RESULTS, "bag", "preds", f"seed_{seed}.parquet")


BLUP_FILE = os.path.join(RESULTS, "blup", "scores.parquet")
