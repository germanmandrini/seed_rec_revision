"""Ablation check: the selected pre-season CatBoost with and without v_first, v_last, v_age.

Compares the original 20-seed ensemble (results/bag_features for validation,
results/testing_trials/bag_features for testing) with the refit that drops the three variables
(results/testing_trials/ablation_vhist/<pool>). Mean yield of the top-ranked genotype per
trial, difference to the HRB and paired difference (ablated minus original) with a cluster
bootstrap over scenario x year cells (10,000 draws, seed 0).

Output (never overwritten): reports/tables/<tag>.csv
Usage: python testing/score_ablation.py --tag ablation_vhist_1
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
import compare_models as CM  # noqa: E402
import score_testing as S  # noqa: E402

NAME = "CatBoost__yield_gap"
ABL = "without v_first, v_last, v_age"
PATHS = {
    "validation": (
        os.path.join(C.RESULTS, "bag_features", NAME, "seeds"),
        os.path.join(S.ROOT, "ablation_vhist", "validation", NAME),
    ),
    "testing": (
        os.path.join(S.ROOT, "bag_features", NAME),
        os.path.join(S.ROOT, "ablation_vhist", "testing", NAME),
    ),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    rows = []
    df_all, _, _ = C.load_data(verbose=False)
    scn = df_all.drop_duplicates(C.TRIAL_KEY)[C.TRIAL_KEY + ["scenario"]]
    for pool, (orig, abl) in PATHS.items():
        D = CM.Data() if pool == "validation" else S.TestData()
        m = {"HRB": D.trial_metrics(D.hrb)["top1"]}
        for name, d in (("original", orig), (ABL, abl)):
            preds = [D.load(os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)]
            ens = np.round(np.mean([D.pct_rank(p) for p in preds], axis=0), 10)
            m[name] = D.trial_metrics(ens)["top1"]
        first = D.cand.iloc[[i[0] for i in D.rows]]
        first = first.drop(columns=["scenario"], errors="ignore").merge(
            scn, on=C.TRIAL_KEY, how="left", validate="m:1"
        )
        assert first["scenario"].notna().all()
        cells = (
            first[["scenario", "year"]]
            .groupby(["scenario", "year"])
            .ngroup()
            .to_numpy()
        )
        n = cells.max() + 1
        cnt = np.bincount(cells, minlength=n).astype(float)
        w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=S.N_BOOT)
        den = w @ cnt

        def ci(diff):
            b = (w @ np.bincount(cells, weights=diff, minlength=n)) / den
            return np.percentile(b, [2.5, 97.5])

        for k, ref, x in (
            ("original", "HRB", m["original"] - m["HRB"]),
            (ABL, "HRB", m[ABL] - m["HRB"]),
            (ABL, "original", m[ABL] - m["original"]),
        ):
            lo, hi = ci(x)
            rows.append(
                dict(
                    pool=pool,
                    system=k,
                    reference=ref,
                    n_trials=len(D.rows),
                    mean_yield=m[k].mean(),
                    diff=x.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
