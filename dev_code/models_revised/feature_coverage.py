"""Coverage of the model families by feature set: how many studies have 20 seeds.

A study = one family x timing x numeric feature group x categorical group x target (a Slurm
tuning folder with tuning_iterations.parquet). "Done" = its best configuration has 20 seed
predictions in results/seeds/<same relative path>/. The stage-1 studies (results/tuning,
no feature-set folder) are the cell geo+SSURGO+GH (+weather) with categorical brand_scn.
The bag-feature studies (results/bag_features[_inseason], tune_bagfeatures.py) are the
column "bag features" (all3 set: GH, GH+, GH++ and the bag's other features).

Output (never overwritten): reports/tables/<tag>_<timing>.csv (long: family, feature set,
studies, done) and <tag>_matrix.csv (done counts, rows = family, columns = timing x feature set)
Usage: python feature_coverage.py --tag feature_coverage_1
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ORDER = {
    "preseason": [
        "geo",
        "geo+SSURGO",
        "geo+GH",
        "geo+SSURGO+GH",
        "geo+SSURGO+GH+GHplus",
        "geo+SSURGO+GH+GHplus2",
        "bag features",
    ],
    "inseason": [
        "geo+weather",
        "geo+SSURGO+weather",
        "geo+weather+GH",
        "geo+SSURGO+weather+GH",
        "geo+SSURGO+weather+GH+GHplus",
        "geo+SSURGO+weather+GH+GHplus2",
        "bag features",
    ],
}
STAGE1 = C.STAGE1_NUM_GROUP


def n_seeds(rel):
    return len(glob.glob(os.path.join(C.RESULTS, "seeds", rel, "seed_*.parquet")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag)
    assert not os.path.exists(out + "_matrix.csv"), "exists"
    rows = []
    for it in glob.glob(
        os.path.join(C.RESULTS, "tuning*", "**", "tuning_iterations.parquet"),
        recursive=True,
    ):
        d = os.path.dirname(it)
        rel = os.path.relpath(d, C.RESULTS)
        p = rel.split(os.sep)
        if p[0] == "tuning":  # tuning/<family>/<timing>/<target>
            fam, timing, fs, cat, target = p[1], p[2], STAGE1[p[2]], "brand_scn", p[3]
        else:  # <stage>/<family>/<timing>/<feature set>/<cat>/<target>
            fam, timing, fs, cat, target = p[1:6]
        rows.append(
            dict(
                family=fam,
                timing=timing,
                feature_set=fs,
                cat=cat,
                target=target,
                seeds=n_seeds(rel),
                stage=p[0],
            )
        )
    for folder, timing in (
        ("bag_features", "preseason"),
        ("bag_features_inseason", "inseason"),
    ):
        for d in glob.glob(os.path.join(C.RESULTS, folder, "*")):
            fam, target = os.path.basename(d).split("__")
            rows.append(
                dict(
                    family=fam,
                    timing=timing,
                    feature_set="bag features",
                    cat="brand_scn",
                    target=target,
                    seeds=len(glob.glob(os.path.join(d, "seeds", "seed_*.parquet"))),
                    stage=folder,
                )
            )
    df = pd.DataFrame(rows).drop_duplicates(
        ["family", "timing", "feature_set", "cat", "target", "stage"]
    )
    df["done"] = df["seeds"] >= 20
    df.to_csv(out + "_studies.csv", index=False)
    g = (
        df.groupby(["family", "timing", "feature_set"])
        .agg(studies=("done", "size"), done=("done", "sum"))
        .reset_index()
    )
    g.to_csv(out + "_long.csv", index=False)
    mats = []
    for timing, cols in ORDER.items():
        m = g[g["timing"] == timing].pivot(
            index="family", columns="feature_set", values="done"
        )
        m = m.reindex(columns=cols).fillna(0).astype(int)
        m.columns = pd.MultiIndex.from_product([[timing], m.columns])
        mats.append(m)
    mat = pd.concat(mats, axis=1).fillna(0).astype(int)
    mat.to_csv(out + "_matrix.csv")
    pd.set_option("display.width", 300, "display.max_columns", 30)
    for timing in ORDER:
        print(timing)
        print(mat[timing].to_string())


if __name__ == "__main__":
    main()
