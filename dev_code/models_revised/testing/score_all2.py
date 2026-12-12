"""Score the rich-set models on every LOYO trial with >= 2 seen genotypes (pool all2).

Test set = all2 (validation trials excluded). Each system is the ensemble (mean within-trial
percentile rank) of the seeds found under <pred-root>/<study>/seed_*.parquet; HRB and the
ex-post Top-1 as references. Delta = Top-1 yield minus HRB, cluster bootstrap over scenario x
year cells (10,000 draws), pooled and by number of seen genotypes in the trial.

Output (never overwritten): reports/tables/<tag>.csv and <tag>_trials.csv
Usage: python testing/score_all2.py --tag all2_1 --studies pre:CatBoost__yield_gap ...
"""

from __future__ import annotations

import argparse
import glob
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

N_BOOT = 10_000
ROOTS = {
    "pre": os.path.join(C.RESULTS, "testing_trials", "all2_pre"),
    "in": os.path.join(C.RESULTS, "testing_trials", "all2_in"),
}
BINS = [(2, 4), (5, 9), (10, 14), (15, 19), (20, 10_000)]


class All2Data(M.Data):
    def __init__(self):
        df, val_pool, _ = C.load_data(verbose=False)
        keys = pools.pool(df, val_pool, "all2")
        folds = C.build_folds(df, keys)
        self.cand = pd.concat([f["heldout"] for f in folds])[
            M.KEY + ["scenario", "yield_kg_ha", "gh_scn_mean_yield_kg_ha"]
        ].reset_index(drop=True)
        self.cand["product_brand"] = self.cand["product_brand"].astype(str)
        trial = self.cand.groupby(C.TRIAL_KEY, sort=False).ngroup().to_numpy()
        self.rows = [np.flatnonzero(trial == t) for t in range(trial.max() + 1)]
        self.y = self.cand["yield_kg_ha"].to_numpy(float)
        self.hrb = self.cand["gh_scn_mean_yield_kg_ha"].to_numpy(float)
        self.trial = trial

    def load(self, path):
        p = pd.read_parquet(path, columns=M.KEY + ["pred"])
        p["product_brand"] = p["product_brand"].astype(str)
        m = self.cand[M.KEY].merge(p, on=M.KEY, how="left", validate="1:1")
        assert m["pred"].notna().all() and len(p) == len(self.cand), path
        return m["pred"].to_numpy(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--studies", nargs="+", required=True, help="timing:study")
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"

    D = All2Data()
    first = D.cand.iloc[[r[0] for r in D.rows]].reset_index(drop=True)
    t = first[C.TRIAL_KEY + ["scenario"]].copy()
    t["n_seen"] = [len(r) for r in D.rows]
    t["HRB"] = D.trial_metrics(D.hrb)["top1"]
    t["Ex-post Top-1"] = [D.y[r].max() for r in D.rows]
    systems = ["Ex-post Top-1"]
    for spec in args.studies:
        timing, study = spec.split(":")
        files = sorted(glob.glob(os.path.join(ROOTS[timing], study, "seed_*.parquet")))
        assert files, spec
        ens = np.round(np.mean([D.pct_rank(D.load(f)) for f in files], axis=0), 10)
        name = f"{study} ({timing}-season, {len(files)} seeds)"
        t[name] = D.trial_metrics(ens)["top1"]
        systems.append(name)
    t.to_csv(out.replace(".csv", "_trials.csv"), index=False)

    cells = t.groupby(["scenario", "year"]).ngroup().to_numpy()
    n = cells.max() + 1
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    tw = w[:, cells].astype(float)
    subsets = [("all", np.ones(len(t), bool))] + [
        (
            f"{lo}-{hi}" if hi < 10_000 else f"{lo}+",
            t["n_seen"].between(lo, hi).to_numpy(),
        )
        for lo, hi in BINS
    ]
    rows = []
    for sub, mask in subsets:
        if not mask.any():
            continue
        for s in systems:
            d = (t[s] - t["HRB"]).to_numpy()[mask]
            ww = tw[:, mask]
            ok = ww.sum(1) > 0
            boot = (ww[ok] * d).sum(1) / ww[ok].sum(1)
            rows.append(
                dict(
                    subset=sub,
                    system=s,
                    n_trials=int(mask.sum()),
                    n_cells=int(len(np.unique(cells[mask]))),
                    hrb_yield=t.loc[mask, "HRB"].mean(),
                    yield_=t.loc[mask, s].mean(),
                    delta=d.mean(),
                    ci_low=np.percentile(boot, 2.5),
                    ci_high=np.percentile(boot, 97.5),
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                )
            )
    res = pd.DataFrame(rows).rename(columns={"yield_": "yield"})
    res.to_csv(out, index=False)
    print(res.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
