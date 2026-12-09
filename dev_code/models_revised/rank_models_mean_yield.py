"""All models ranked by mean top-1 yield over the 295 validation trials.

Every model has exactly 20 seeds: seeds 1-20 that exist, then the lowest replacement
seeds (21, 22, ...) where a seed crashed in the solver. Per model:
  ens_top1    ensemble (mean within-trial percentile rank of the 20 seeds): mean
              observed yield (kg/ha) of its top-1 pick, averaged over trials
  seed_top1   the same for each single seed, averaged over the 20 seeds
  ens_top5 / seed_top5   top-5 versions (mean yield of the 5 best-ranked)
HRB, BLUP and the linear bag (seed 2026) are added as reference rows. Models with
fewer than 20 usable seeds are left out (listed in the printout).

Output (never overwritten): reports/tables/<tag>.csv
Usage: python rank_models_mean_yield.py --tag models_mean_yield_1 [--procs 8]
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

KEY = C.TRIAL_KEY + ["product_brand"]
G = {}


def init():
    df, val_pool, _ = C.load_data(verbose=False)
    folds = C.build_folds(df, val_pool)
    cand = pd.concat([f["heldout"] for f in folds])[
        KEY + ["yield_kg_ha", "gh_scn_mean_yield_kg_ha"]
    ].reset_index(drop=True)
    G["cand"] = cand
    G["trial"] = cand.groupby(C.TRIAL_KEY, sort=False).ngroup().to_numpy()
    G["y"] = cand["yield_kg_ha"].to_numpy(float)
    G["n"] = G["trial"].max() + 1


def topk(score, k):
    trial, y = G["trial"], G["y"]
    order = np.lexsort((-score, trial))
    t = trial[order]
    start = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    pos = np.arange(len(t)) - start[t]
    sel = pos < k
    return (
        np.bincount(t[sel], weights=y[order][sel], minlength=G["n"]).sum() / k / G["n"]
    )


def pct_rank(pred):
    return pd.Series(pred).groupby(G["trial"]).rank(pct=True).to_numpy()


def load(path):
    p = pd.read_parquet(path, columns=KEY + ["pred"])
    m = G["cand"][KEY].merge(p, on=KEY, how="left", validate="1:1")
    assert m["pred"].notna().all() and len(p) == len(G["cand"]), path
    return m["pred"].to_numpy(float)


def score_study(d):
    files = [
        os.path.join(d, f"seed_{s}.parquet")
        for s in range(1, 200)
        if os.path.exists(os.path.join(d, f"seed_{s}.parquet"))
    ][:20]
    if len(files) < 20:
        return d, None
    preds = [load(f) for f in files]
    ens = np.round(np.mean([pct_rank(p) for p in preds], axis=0), 10)
    return d, dict(
        ens_top1=topk(ens, 1),
        seed_top1=np.mean([topk(p, 1) for p in preds]),
        ens_top5=topk(ens, 5),
        seed_top5=np.mean([topk(p, 5) for p in preds]),
        n_seeds=len(files),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists, not overwriting: {out}"
    init()
    seeds = os.path.join(C.RESULTS, "seeds")
    dirs = sorted(
        os.path.dirname(f)
        for f in glob.glob(os.path.join(seeds, "**", "seed_1.parquet"), recursive=True)
    )
    with mp.Pool(args.procs) as pool:
        res = pool.map(score_study, dirs, chunksize=8)
    rows, short = [], []
    for d, r in res:
        rel = os.path.relpath(d, seeds)
        if r is None:
            short.append(rel)
            continue
        parts = rel.split(os.sep)
        timing = "preseason" if "preseason" in parts else "inseason"
        rows.append(dict(model=rel, timing=timing, family=parts[1], **r))
    ref = {
        "HRB": G["cand"]["gh_scn_mean_yield_kg_ha"].to_numpy(float),
        "BLUP": load(os.path.join(C.RESULTS, "blup", "scores.parquet")),
        "linear bag": load(
            os.path.join(C.RESULTS, "bag", "preds", "seed_2026.parquet")
        ),
    }
    for name, s in ref.items():
        rows.append(
            dict(
                model=name,
                timing="",
                family="reference",
                ens_top1=topk(s, 1),
                ens_top5=topk(s, 5),
            )
        )
    df = pd.DataFrame(rows).sort_values("ens_top1", ascending=False)
    df.to_csv(out, index=False)
    print(f"{len(df)} models; {len(short)} without 20 seeds (left out)")
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    for t in ("preseason", "inseason"):
        d = df[df["timing"] == t].head(20)
        print(f"\n== {t}: top 20 by ensemble top-1 yield (kg/ha)")
        print(
            d[["model", "ens_top1", "seed_top1", "ens_top5"]]
            .round(1)
            .to_string(index=False)
        )
    print(
        df[df["family"] == "reference"][["model", "ens_top1", "ens_top5"]]
        .round(1)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
