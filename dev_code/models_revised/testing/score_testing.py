"""Score the testing trials (345): HRB, ex-post references, the two bags and the two
comparators; cluster bootstrap by scenario x year cell; one tidy predictions table.

Models (20-seed ensembles = mean within-trial percentile rank of seeds 1-20):
  linear bag pre-season / in-season
  XGBoost-NDCG pre-season, MLP-128x64 in-season (comparators)
References: HRB; ex-post Top-1 (best observed genotype); ex-post Top-5 random (expected
yield of a random pick among the five best observed); random pick (trial mean).
Statistics: 10,000 bootstrap draws over scenario x year cells. delta = system minus HRB.
Letters: systems sharing a letter do not differ (95% interval of the paired difference
in mean yield contains 0; no multiplicity adjustment).

Outputs (never overwritten): reports/tables/<tag>.csv and
results/testing_trials/predictions_tidy.parquet (written once)
Usage: python testing/score_testing.py --tag testing_results_1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import compare_models as M  # noqa: E402
import pools  # noqa: E402

ROOT = os.path.join(C.RESULTS, "testing_trials")
COMPARATORS = {
    "XGBoost-NDCG (pre-season)": "tuning_factorial/XGBoost-NDCG/preseason/geo+SSURGO+GH/brand_pack/yield_kg_ha",
    "MLP-128x64 (in-season)": "tuning_factorial/MLP-128x64/inseason/geo+weather+GH/brand_name_scn/yield_gap",
}
N_BOOT = 10_000


class TestData(M.Data):
    """Same candidates and helpers as compare_models.Data, for the testing trials."""

    def __init__(self):
        df, val_pool, _ = C.load_data(verbose=False)
        keys = pools.pool(df, val_pool, "testing")
        folds = C.build_folds(df, keys)
        self.cand = pd.concat([f["heldout"] for f in folds])[
            M.KEY + ["scenario", "yield_kg_ha", "gh_scn_mean_yield_kg_ha"]
        ].reset_index(drop=True)
        trial = self.cand.groupby(C.TRIAL_KEY, sort=False).ngroup().to_numpy()
        self.rows = [np.flatnonzero(trial == t) for t in range(trial.max() + 1)]
        self.y = self.cand["yield_kg_ha"].to_numpy(float)
        self.hrb = self.cand["gh_scn_mean_yield_kg_ha"].to_numpy(float)
        self.trial = trial


def seed_dirs(D):
    """name -> list of (seed, path)."""
    out = {}
    for name, folder in (
        ("Linear bag (pre-season)", "bag"),
        ("Linear bag (in-season)", "bag_inseason"),
    ):
        d = os.path.join(ROOT, folder, "preds")
        out[name] = [(s, os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)]
    for name, rel in COMPARATORS.items():
        d = os.path.join(ROOT, "seeds", rel)
        out[name] = [(s, os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)]
    return out


def letters(names, diff_sig):
    """Compact letter display from a symmetric matrix of significant differences."""
    n = len(names)
    groups = [set(range(n))]
    for i in range(n):
        for j in range(i + 1, n):
            if diff_sig[i, j]:
                new = []
                for g in groups:
                    if i in g and j in g:
                        new += [g - {i}, g - {j}]
                    else:
                        new.append(g)
                groups = [
                    g
                    for k, g in enumerate(new)
                    if not any(
                        (g < h) or (g == h and k > m)
                        for m, h in enumerate(new)
                        if m != k
                    )
                ]
    return {
        names[i]: "".join(chr(97 + k) for k, g in enumerate(groups) if i in g)
        for i in range(n)
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    tidy_path = os.path.join(ROOT, "predictions_tidy.parquet")
    assert not os.path.exists(out) and not os.path.exists(tidy_path), "exists"
    D = TestData()
    n_trials = len(D.rows)
    print(f"{n_trials} testing trials, {len(D.cand)} candidates", flush=True)
    hrb_m = D.trial_metrics(D.hrb)
    systems, tidy = {}, []
    systems["HRB"] = hrb_m["top1"]
    for name, score in (("HRB", D.hrb),):
        tidy.append(D.cand.assign(configuration=name, seed=0, prediction=score))
    best = np.array([np.sort(D.y[i])[::-1] for i in D.rows], dtype=object)
    systems["Ex-post Top-1"] = np.array([b[0] for b in best])
    systems["Ex-post Top-5 random"] = np.array([b[:5].mean() for b in best])
    systems["Random pick"] = np.array([D.y[i].mean() for i in D.rows])
    for name, files in seed_dirs(D).items():
        preds = [(s, D.load(f)) for s, f in files]
        for s, p in preds:
            tidy.append(D.cand.assign(configuration=name, seed=s, prediction=p))
        ens = np.round(np.mean([D.pct_rank(p) for _, p in preds], axis=0), 10)
        systems[name] = D.trial_metrics(ens)["top1"]
        if len(preds) > 1:
            single = [D.trial_metrics(p)["top1"].mean() for _, p in preds]
            print(name, "single-seed SD", round(float(np.std(single, ddof=1)), 2))
    pd.concat(tidy).rename(columns={"product_brand": "genotype"})[
        ["id_trial", "scenario", "year", "configuration", "seed", "genotype"]
        + ["prediction", "yield_kg_ha"]
    ].to_parquet(tidy_path, index=False)

    # cluster bootstrap over scenario x year cells
    cells = (
        pd.DataFrame(
            {k: [D.cand.iloc[i[0]][k] for i in D.rows] for k in ("scenario", "year")}
        )
        .groupby(["scenario", "year"])
        .ngroup()
        .to_numpy()
    )
    n_cells = cells.max() + 1
    cnt = np.bincount(cells, minlength=n_cells).astype(float)
    rng = np.random.default_rng(0)
    w = rng.multinomial(n_cells, np.full(n_cells, 1 / n_cells), size=N_BOOT)
    den = w @ cnt
    names = list(systems)
    mean_boot = {
        k: (w @ np.bincount(cells, weights=v, minlength=n_cells)) / den
        for k, v in systems.items()
    }
    sig = np.zeros((len(names), len(names)), bool)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            lo, hi = np.percentile(
                mean_boot[names[a]] - mean_boot[names[b]], [2.5, 97.5]
            )
            sig[a, b] = sig[b, a] = lo > 0 or hi < 0
    order = sorted(names, key=lambda k: -systems[k].mean())
    letter = letters(
        order,
        sig[
            np.ix_([names.index(k) for k in order] * 1, [names.index(k) for k in order])
        ],
    )
    rows = []
    for k in order:
        d = mean_boot[k] - mean_boot["HRB"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diff = systems[k] - systems["HRB"]
        rows.append(
            dict(
                system=k,
                n_trials=n_trials,
                n_cells=int(n_cells),
                mean_yield=systems[k].mean(),
                delta_vs_hrb=diff.mean(),
                delta_lo=lo,
                delta_hi=hi,
                wins=int((diff > 1e-9).sum()),
                ties=int((diff.__abs__() <= 1e-9).sum()),
                losses=int((diff < -1e-9).sum()),
                letter=letter[k],
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
