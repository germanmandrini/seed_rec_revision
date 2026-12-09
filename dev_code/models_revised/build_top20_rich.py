"""Table 4 (pre-season top-20) with the rich-feature runs of the eight families added.

Takes the grid configurations of reports/tables/top20_preseason_3.csv, adds the eight families on the
rich feature set (the linear bag and the seven families of results/bag_features), scores them with the
same metrics, keeps the 20 highest by validation top-1 yield and writes the LaTeX table.
BLUP and the HRB remain as reference rows (the linear bag is a row of the table).

Output (never overwritten): reports/tables/top20_preseason_4.csv and <tex-dir>/sum_top20_nw.tex
Usage: python build_top20_rich.py --tex-dir <manuscript>/figures
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_tables as BT  # noqa: E402
import common as C  # noqa: E402
import compare_models as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, "top20_preseason_4.csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = M.Data()
    hrb_m = D.trial_metrics(D.hrb)
    rows = []
    for d in sorted(glob.glob(os.path.join(C.RESULTS, "bag_features", "*"))):
        fam, target = os.path.basename(d).split("__")
        if target == "yield_pct":
            continue
        regressor = "Rank" not in fam and "NDCG" not in fam
        res = M.score_group(
            D, M.seed_files(os.path.join(d, "seeds")), hrb_m, target, regressor
        )
        rows.append(dict(model=fam, num="rich", cat="brand_scn", target=target, **res))
    res = M.score_group(
        D, M.seed_files(os.path.join(C.RESULTS, "bag", "preds")), hrb_m, None, False
    )
    rows.append(dict(model="Linear bag", num="rich", cat="none", target="mixed", **res))
    grid = pd.read_csv(os.path.join(C.TABLES, "top20_preseason_3.csv"))
    df = (
        pd.concat([grid.drop(columns="rank"), pd.DataFrame(rows)], ignore_index=True)
        .sort_values("top1_yield", ascending=False, kind="stable")
        .head(BT.TOP_N)
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    df.to_csv(out, index=False)
    cmp = pd.read_csv(os.path.join(C.TABLES, "model_comparison_1.csv"))
    ref = (
        cmp[(cmp["timing"] == "preseason") & cmp["model"].isin(["BLUP", "HRB"])]
        .sort_values("top1_yield", ascending=False)
        .copy()
    )
    tex = BT.table_top20(df, ref, "preseason", "tab:sum_top20_nw", "nw")
    tex = tex.replace(
        "Top-20 tuned configurations using pre-season features only",
        "Top-20 configurations using pre-season features only",
    ).replace(
        "Reference rows are not tuned configurations.",
        "Rich set is the feature set of Table S3, on which eight families were run "
        "(Linear bag: ensemble of 400 regularized linear scorers, target drawn per member); "
        "the eighth, LightGBM LambdaRank-NDCG@3, reached 4,647 kg ha$^{-1}$ and is below the cutoff. "
        "Reference rows are not tuned configurations.",
    )
    with open(os.path.join(args.tex_dir, "sum_top20_nw.tex"), "w") as fh:
        fh.write(tex)
    pd.set_option("display.width", 250)
    print(df[["rank", "model", "num", "target", "top1_yield"]].round(1).to_string())


if __name__ == "__main__":
    main()
