"""Quick forward test: selected pre-season model (CatBoost, rich set, yield gap) on 2025.

Uses existing 20-seed predictions of the 2025 LOYO fold, which is trained on 2021-2024 only;
seen pool, HRB and genotype history of 2025 also come from 2021-2024. Trials: all 2025 trials
with 15 or more seen genotypes (validation 15-19 plus testing 20+). No training.

Ensemble = mean within-trial percentile rank of seeds 1-20 (as score_testing_final.py).
CI: cluster bootstrap over the scenarios of 2025, 10,000 draws.

Output (never overwritten): reports/tables/<tag>.csv
Usage: python testing/quick_forward_2025.py --tag forward2025_1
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
import score_testing as S  # noqa: E402

YEAR = 2025
N_BOOT = 10_000
VAL_DIR = os.path.join(C.RESULTS, "bag_features", "CatBoost__yield_gap", "seeds")
TEST_DIR = os.path.join(S.ROOT, "bag_features", "CatBoost__yield_gap")


def year_metrics(D, seed_dir, set_name):
    """Per-trial Top-1 yield of HRB, model ensemble and ex-post refs, year YEAR only."""
    preds = [D.load(os.path.join(seed_dir, f"seed_{s}.parquet")) for s in range(1, 21)]
    ens = np.round(np.mean([D.pct_rank(p) for p in preds], axis=0), 10)
    model = D.trial_metrics(ens)["top1"]
    hrb = D.trial_metrics(D.hrb)["top1"]
    rows = []
    for t, idx in enumerate(D.rows):
        first = D.cand.iloc[idx[0]]
        if first["year"] != YEAR:
            continue
        obs = np.sort(D.y[idx])[::-1]
        rows.append(
            dict(
                set=set_name,
                id_trial=first["id_trial"],
                scenario=first["scenario"],
                n_seen=len(idx),
                hrb=hrb[t],
                model=model[t],
                expost_top1=obs[0],
                expost_top5_random=obs[:5].mean(),
            )
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"

    val = M.Data()
    val.cand = val.cand.merge(
        C.load_data(verbose=False)[1][C.TRIAL_KEY + ["scenario"]].drop_duplicates(),
        on=C.TRIAL_KEY,
        how="left",
        validate="m:1",
    )
    t = pd.concat(
        [
            year_metrics(val, VAL_DIR, "validation (15-19)"),
            year_metrics(S.TestData(), TEST_DIR, "testing (20+)"),
        ],
        ignore_index=True,
    )
    t.to_csv(out.replace(".csv", "_trials.csv"), index=False)

    cells = t.groupby("scenario").ngroup().to_numpy()
    n = cells.max() + 1
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    tw = w[:, cells]  # trial weights per draw
    rows = []
    for subset, mask in [
        ("all 15+", np.ones(len(t), bool)),
        ("validation (15-19)", (t["set"] == "validation (15-19)").to_numpy()),
        ("testing (20+)", (t["set"] == "testing (20+)").to_numpy()),
    ]:
        for system in ["hrb", "model", "expost_top1", "expost_top5_random"]:
            d = (t[system] - t["hrb"]).to_numpy()[mask]
            ww = tw[:, mask].astype(float)
            ok = ww.sum(1) > 0
            boot = (ww[ok] * d).sum(1) / ww[ok].sum(1)
            rows.append(
                dict(
                    subset=subset,
                    system=system,
                    n_trials=int(mask.sum()),
                    n_scenarios=int(t.loc[mask, "scenario"].nunique()),
                    mean_yield=t.loc[mask, system].mean(),
                    delta_vs_hrb=d.mean(),
                    ci_low=np.percentile(boot, 2.5),
                    ci_high=np.percentile(boot, 97.5),
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                )
            )
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(res.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
