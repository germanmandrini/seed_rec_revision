"""Step 2: seen pool, validation trials, HRB, genotype history and leakage channels.

Reads only. The scramble test recomputes the genotype-history aggregates of common.py
(no model is fitted). Mixed-model and Linear bag features are not rebuilt here.

Usage: python dev_code/check/c2_data_leakage.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import lib as L

sys.path.insert(0, os.path.join(L.REPO, "dev_code", "models_revised"))
import common as C  # noqa: E402

RESULT = []


def note(check, value, ok=None):
    RESULT.append({"check": check, "value": value, "ok": ok})
    flag = {True: "ok  ", False: "FAIL", None: "info"}[ok]
    print(f"[{flag}] {check}: {value}")


def same(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-2, equal_nan=True)


def main():
    df = L.load_data()
    cand = L.candidates(df)
    scorer = L.Scorer(cand)

    # --- pools -----------------------------------------------------------------------
    pdf, val_pool, hrb_val = C.load_data(verbose=False)
    mine = set(map(tuple, cand[["id_trial", "product_brand"]].astype(str).to_numpy()))
    theirs = set(
        map(tuple, val_pool[["id_trial", "product_brand"]].astype(str).to_numpy())
    )
    note("validation trials", len(scorer.trials), len(scorer.trials) == 295)
    note(
        "candidate set equals common.validation_pool",
        len(mine ^ theirs),
        mine == theirs,
    )
    size = cand.groupby("id_trial").size()
    note("seen genotypes per trial (min-max)", f"{size.min()}-{size.max()}")
    note(
        "trials per year",
        cand.drop_duplicates("id_trial").year.value_counts().sort_index().to_dict(),
    )
    note("scenarios among validation trials", cand["scenario"].nunique())
    n = df[df["scenario"].notna()].groupby("id_trial")["seen"].sum()
    big = set(n[n >= 20].index)
    note("trials with >= 20 seen genotypes (counted, never scored)", len(big))
    note(
        "validation trials among them",
        len(big & set(cand["id_trial"])),
        not big & set(cand["id_trial"]),
    )
    note(
        "stored 'seen' column differs from recomputed (rows; not used by models)",
        int((df["seen"] != df["seen_stored"]).sum()),
    )

    # --- HRB -------------------------------------------------------------------------
    note(
        "candidates without HRB history",
        int(cand["hrb"].isna().sum()),
        cand["hrb"].notna().all(),
    )
    top = scorer.topk(cand["hrb"].to_numpy(), 1)
    note(
        "HRB top-1 mean yield",
        round(float(top.mean()), 2),
        round(float(top.mean()), 1) == 4577.3,
    )
    first = scorer.topk(cand["hrb"].to_numpy(), 5)
    note("HRB top-5 mean yield", round(float(first.mean()), 2))
    folds = C.build_folds(pdf, val_pool, gh_plus=2)
    held = pd.concat([f["heldout"] for f in folds])
    k = pd.MultiIndex.from_frame(held[L.KEY].astype(str))
    gh = pd.Series(held["gh_scn_mean_yield_kg_ha"].to_numpy(), k).reindex(scorer.key)
    note(
        "HRB score equals held-out GH mean yield",
        f"{np.nanmax(np.abs(gh.to_numpy() - cand['hrb'])):.4f} max abs diff",
        same(gh, cand["hrb"]),
    )

    # --- genotype history: own computation for every fold and row year ---------------
    worst = 0.0
    for fold in folds:
        test = fold["year"]
        parts = [(fold["heldout"], [test])]
        parts += [(g, [y, test]) for y, g in fold["train"].groupby("year")]
        for rows, excluded in parts:
            m = (
                df[~df["year"].isin(excluded)]
                .groupby(L.GENO)[["yield_kg_ha", "yield_gap"]]
                .mean()
            )
            ref = m.reindex(pd.MultiIndex.from_frame(rows[L.GENO])).to_numpy()
            got = rows[C.GH].to_numpy()
            assert (np.isnan(ref) == np.isnan(got)).all(), "GH missing-value pattern"
            worst = max(worst, float(np.nanmax(np.abs(ref - got), initial=0.0)))
    note(
        "GH (train and held-out rows) vs own 'exclude {y, T}' means, max abs diff kg/ha",
        f"{worst:.4f}",
        worst < 0.05,
    )

    # --- scramble the held-out year's yields -----------------------------------------
    gh_cols = C.GH + C.GH_PLUS + C.GH_PLUS2
    for year in sorted(pdf["year"].unique()):
        bad = pdf.copy()
        rows = bad["year"] == year
        rng = np.random.default_rng(0)
        for c in ["yield_kg_ha", "yield_gap", "yield_rel", "yield_pct", "yield_loss"]:
            if c in bad:
                v = bad.loc[rows, c].to_numpy()
                bad.loc[rows, c] = (rng.permutation(v) * 1.7).astype(v.dtype)
        a = C.add_gh_for_fold(pdf, year, plus=2)
        b = C.add_gh_for_fold(bad, year, plus=2)
        changed = [
            c
            for c in gh_cols
            if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
        ]
        note(
            f"scramble {year}: GH / GH+ / GH+2 columns that change",
            changed or "none",
            not changed,
        )
        h0 = C.hrb_ranking(pdf).query("year == @year")["score"].to_numpy()
        h1 = C.hrb_ranking(bad).query("year == @year")["score"].to_numpy()
        note(
            f"scramble {year}: HRB scores unchanged",
            bool(np.array_equal(h0, h1)),
            np.array_equal(h0, h1),
        )

    # --- BLUP: scores must be consistent with a fit that excludes the year ------------
    b = pd.read_parquet(L.BLUP_FILE)
    vc = pd.read_parquet(os.path.join(L.RESULTS, "blup", "variance_components.parquet"))
    note(
        "BLUP variance components: scenario x year fits",
        f"{len(vc)} (converged {int(vc['converged'].sum())}, optimizers {vc['optimizer'].value_counts().to_dict()})",
        bool(vc["converged"].all()),
    )
    note(
        "BLUP score constant per genotype within scenario x year",
        int(b.groupby(["scenario", "year", "product_brand"])["pred"].nunique().max()),
        b.groupby(["scenario", "year", "product_brand"])["pred"].nunique().max() == 1,
    )

    # --- other leakage channels -------------------------------------------------------
    years = df.groupby("id_trial")["year"].nunique()
    note(
        "trials spanning more than one year", int((years > 1).sum()), (years <= 1).all()
    )
    rec = df[["id_loc", "product_brand", "yield_kg_ha", "year"]]
    dup = rec.groupby(["id_loc", "product_brand", "yield_kg_ha"])["year"].nunique()
    note(
        "same location, genotype and yield recorded in two years (rows)",
        int((dup > 1).sum()),
        (dup <= 1).all(),
    )
    sig = (
        df.sort_values(["id_trial", "product_brand"])
        .groupby("id_trial")
        .apply(
            lambda g: (
                len(g),
                tuple(g["product_brand"]),
                tuple(g["yield_kg_ha"].round(1)),
            ),
            include_groups=False,
        )
    )
    year_of = df.groupby("id_trial")["year"].first()
    cross = year_of.groupby(sig).nunique()
    note(
        "identical trials copied across years",
        int((cross > 1).sum()),
        (cross <= 1).all(),
    )

    base = df["id_trial"].str.replace(r"_(early|late)$", "", regex=True)
    gap = df["yield_kg_ha"] - df.groupby(base)["yield_kg_ha"].transform("mean")
    d = (gap - df["yield_gap"]).abs()
    note(
        "yield_gap vs yield minus mean of the (unsplit) trial: share of rows within 50 kg/ha",
        f"{(d < 50).mean():.3f} (median abs diff {d.median():.1f})",
    )

    pos = cand.groupby("id_trial").cumcount()
    r = (
        cand.assign(pos=pos)
        .groupby("id_trial")[["pos", "yield_kg_ha"]]
        .corr(method="spearman")
        .iloc[0::2, 1]
    )
    note(
        "file row order vs yield within trial, mean Spearman (ties take first row)",
        f"{r.mean():+.3f}",
        abs(r.mean()) < 0.1,
    )
    order = cand.groupby("id_trial")["product_brand"].apply(
        lambda s: s.is_monotonic_increasing
    )
    note(
        "trials whose candidate rows are in alphabetical genotype order",
        f"{order.mean():.3f}",
    )
    note(
        "random pick mean yield on candidates",
        round(float(cand.groupby("id_trial")["yield_kg_ha"].mean().mean()), 1),
    )
    note(
        "first-row pick mean yield",
        round(
            float(cand.groupby("id_trial", sort=False)["yield_kg_ha"].first().mean()), 1
        ),
    )

    # --- Linear bag artefacts ----------------------------------------------------------
    for f in ["cache", "leakage_test.json"]:
        p = os.path.join(L.RESULTS, "bag", f)
        note(f"results/bag/{f} stored", os.path.exists(p))

    L.save(pd.DataFrame(RESULT), "c2_data_leakage.csv")


if __name__ == "__main__":
    main()
