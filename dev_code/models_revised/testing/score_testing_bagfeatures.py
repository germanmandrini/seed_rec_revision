"""Testing trials (345), pre-season: the winner and the runner-up chosen on the 295 validation trials.

Winner: CatBoost on the linear bag's features (results/testing_trials/bag_features/, from
bagfeatures_testing.py); runner-up: the linear bag (results/testing_trials/bag/preds, already
predicted). Both are 20-seed ensembles (mean within-trial percentile rank of seeds 1-20).
Cluster bootstrap over scenario x year cells (10,000 draws, same draws as score_testing.py);
delta = system minus HRB, plus the paired difference winner minus runner-up.

Output (never overwritten): reports/tables/<tag>.csv
Usage: python testing/score_testing_bagfeatures.py --tag testing_bagfeatures_1 [--season pre|in]
(in-season: winner CatBoost on bag features, results/testing_trials/bag_features_inseason/, and the
in-season linear bag as runner-up)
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

SYSTEMS_BY_SEASON = {
    "pre": {
        "CatBoost on bag features (pre-season)": os.path.join(
            S.ROOT, "bag_features", "CatBoost__yield_gap"
        ),
        "Linear bag (pre-season)": os.path.join(S.ROOT, "bag", "preds"),
    },
    "in": {
        "CatBoost on bag features (in-season)": os.path.join(
            S.ROOT, "bag_features_inseason", "CatBoost__yield_gap"
        ),
        "Linear bag (in-season)": os.path.join(S.ROOT, "bag_inseason", "preds"),
    },
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--season", choices=["pre", "in"], default="pre")
    args = ap.parse_args()
    SYSTEMS = SYSTEMS_BY_SEASON[args.season]
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = S.TestData()
    sysm = {"HRB": D.trial_metrics(D.hrb)["top1"]}
    sysm["Random pick"] = np.array([D.y[i].mean() for i in D.rows])
    for name, d in SYSTEMS.items():
        preds = [D.load(os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)]
        single = [D.trial_metrics(p)["top1"].mean() for p in preds]
        print(name, "single-seed SD", round(float(np.std(single, ddof=1)), 2))
        ens = np.round(np.mean([D.pct_rank(p) for p in preds], axis=0), 10)
        sysm[name] = D.trial_metrics(ens)["top1"]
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

    def ci(diff):
        boot = (w @ np.bincount(cells, weights=diff, minlength=n_cells)) / den
        return np.percentile(boot, [2.5, 97.5])

    names = list(SYSTEMS)
    rows = []
    for k in ["HRB", "Random pick"] + names:
        diff = sysm[k] - sysm["HRB"]
        lo, hi = ci(diff)
        rows.append(
            dict(
                system=k,
                reference="HRB",
                n_trials=len(D.rows),
                mean_yield=sysm[k].mean(),
                diff=diff.mean(),
                lo=lo,
                hi=hi,
                wins=int((diff > 1e-9).sum()),
                losses=int((diff < -1e-9).sum()),
            )
        )
    diff = sysm[names[0]] - sysm[names[1]]
    lo, hi = ci(diff)
    rows.append(
        dict(
            system=names[0],
            reference=names[1],
            n_trials=len(D.rows),
            mean_yield=sysm[names[0]].mean(),
            diff=diff.mean(),
            lo=lo,
            hi=hi,
            wins=int((diff > 1e-9).sum()),
            losses=int((diff < -1e-9).sum()),
        )
    )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
