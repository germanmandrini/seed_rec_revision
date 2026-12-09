"""Compare each family on the bag's feature set with the same family on its usual features and
with the linear bag (validation trials, 20-seed ensembles; --season pre or in).

Reads results/bag_features[_inseason]/<family>__<target>/seeds (tune_bagfeatures.py), the best usual
configuration of the family from reports/tables/model_comparison_1.csv, and the bag.
Output (never overwritten): reports/tables/<tag>.csv
Usage: python score_bagfeatures.py --tag bag_features_comparison_1 [--season in]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import compare_models as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--season", choices=["pre", "in"], default="pre")
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    timing = "preseason" if args.season == "pre" else "inseason"
    folder = "bag_features" if args.season == "pre" else "bag_features_inseason"
    D = M.Data()
    hrb_m = D.trial_metrics(D.hrb)
    cmp = pd.read_csv(os.path.join(C.TABLES, "model_comparison_1.csv"))
    seeds = os.path.join(C.RESULTS, "seeds")
    rows = []
    for d in sorted(glob.glob(os.path.join(C.RESULTS, folder, "*"))):
        family, target = os.path.basename(d).split("__")
        files = sorted(glob.glob(os.path.join(d, "seeds", "seed_*.parquet")))
        if len(files) < 20:
            print("skip (seeds missing):", os.path.basename(d), len(files))
            continue
        regressor = "Rank" not in family and "NDCG" not in family
        new = M.score_group(D, files[:20], hrb_m, target, regressor)
        usual = cmp[(cmp["timing"] == timing) & (cmp["model"] == family)].iloc[0]
        rows.append(
            dict(
                family=family,
                target=target,
                top1_bag_features=new["top1_yield"],
                delta_bag_features=new["top1_delta"],
                spearman_bag_features=new["spearman"],
                top1_usual_features=usual["top1_yield"],
                delta_usual_features=usual["top1_delta"],
                gain_from_features=new["top1_yield"] - usual["top1_yield"],
                seed_sd_bag_features=new["seed_top1_sd"],
            )
        )
        print(rows[-1], flush=True)
    bag = cmp[
        (cmp["timing"] == timing) & (cmp["model"] == "linear bag (20 seeds)")
    ].iloc[0]
    df = pd.DataFrame(rows).sort_values("top1_bag_features", ascending=False)
    df["top1_linear_bag"] = bag["top1_yield"]
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
