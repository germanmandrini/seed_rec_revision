"""Final testing table (345 testing trials): the two selected systems per setting and the references.

Systems (all 20-seed ensembles, mean within-trial percentile rank of seeds 1-20): the model with the
highest validation yield of each setting (CatBoost on the rich set, pre-season and in-season); plus
the HRB and the ex-post references. Cluster bootstrap over scenario x year cells (10,000 draws, same
draws as score_testing.py), letters from the paired difference in mean yield.

Output (never overwritten): reports/tables/<tag>.csv (same columns as testing_results_1.csv)
Usage: python testing/score_testing_final.py --tag testing_results_2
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
import score_testing as S  # noqa: E402

SYSTEMS = {
    "CatBoost, rich set (pre-season)": ("bag_features", "CatBoost__yield_gap"),
    "CatBoost, rich set (in-season)": ("bag_features_inseason", "CatBoost__yield_gap"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = S.TestData()
    systems = {"HRB": D.trial_metrics(D.hrb)["top1"]}
    best = [np.sort(D.y[i])[::-1] for i in D.rows]
    systems["Ex-post Top-1"] = np.array([b[0] for b in best])
    systems["Ex-post Top-5 random"] = np.array([b[:5].mean() for b in best])
    for name, parts in SYSTEMS.items():
        d = os.path.join(S.ROOT, *parts)
        preds = [D.load(os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)]
        ens = np.round(np.mean([D.pct_rank(p) for p in preds], axis=0), 10)
        systems[name] = D.trial_metrics(ens)["top1"]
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
    w = np.random.default_rng(0).multinomial(
        n_cells, np.full(n_cells, 1 / n_cells), size=S.N_BOOT
    )
    den = w @ cnt
    names = list(systems)
    boot = {
        k: (w @ np.bincount(cells, weights=v, minlength=n_cells)) / den
        for k, v in systems.items()
    }
    sig = np.zeros((len(names), len(names)), bool)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            lo, hi = np.percentile(boot[names[a]] - boot[names[b]], [2.5, 97.5])
            sig[a, b] = sig[b, a] = lo > 0 or hi < 0
    order = sorted(names, key=lambda k: -systems[k].mean())
    idx = [names.index(k) for k in order]
    letter = S.letters(order, sig[np.ix_(idx, idx)])
    rows = []
    for k in order:
        lo, hi = np.percentile(boot[k] - boot["HRB"], [2.5, 97.5])
        diff = systems[k] - systems["HRB"]
        rows.append(
            dict(
                system=k,
                n_trials=len(D.rows),
                n_cells=int(n_cells),
                mean_yield=systems[k].mean(),
                delta_vs_hrb=diff.mean(),
                delta_lo=lo,
                delta_hi=hi,
                wins=int((diff > 1e-9).sum()),
                ties=int((np.abs(diff) <= 1e-9).sum()),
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
