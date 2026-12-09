"""Tables 3, 4, 5 (and the by-setting supplement) with the rich feature set in the pool.

The rich set (Table S3) is one more feature set: the eight tuned families on it (results/bag_features
pre-season, results/bag_features_inseason in-season) are scored with
the same metrics as the grid and merged with the grid results (validation trials only):
  sum_per_model.tex   Table 3: best configuration of each family over all feature sets and both settings
  sum_top20_nw.tex    Table 4: top-20 pre-season (grid top20_preseason_3.csv + rich rows)
  sum_top20_ww.tex    Table 5: top-20 in-season  (grid top20_inseason_3.csv + rich rows)
  supp_per_model.tex  best configuration of each family by setting
Nothing is scored on the testing trials. Written to --tex-dir (use a preview folder first).

Output (never overwritten): reports/tables/top20_preseason_<tag>.csv, top20_inseason_<tag>.csv,
reports/tables/model_comparison_<tag>.csv and the .tex files in --tex-dir.
Usage: python build_tables_rich.py --tag 5 --tex-dir <folder>
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_tables as BT  # noqa: E402
import common as C  # noqa: E402
import compare_models as M  # noqa: E402

FOLDERS = {"preseason": "bag_features", "inseason": "bag_features_inseason"}
CAPTION3 = (
    "Best configuration of each model family over all feature sets and both settings, on the 295 "
    "validation trials (15 to 19 seen genotypes per trial). Setting is the information used by that "
    "configuration (pre: pre-season; in: in-season). Values are for 20-seed ensembles. Average yield "
    "is the observed yield of the top-ranked genotype, averaged over trials. RMSE adjusted is the "
    "within-trial centred RMSE (regression models only). Spearman $\\rho$, chance-adjusted Top-10 "
    "overlap and NDCG@3 are per-trial averages (random NDCG@3: {rnd:.3f}). Ensemble gain is the "
    "20-seed ensemble yield minus the mean single-seed yield; seed SD is the SD of the single-seed "
    "yield. Results by setting are in "
    "Table~\\ref{{tab:supp_per_model}}. Configurations were chosen "
    "on these trials, so the values are optimistic."
)


def rich_rows(D, hrb_m, timing):
    rows = []
    for d in sorted(glob.glob(os.path.join(C.RESULTS, FOLDERS[timing], "*"))):
        fam, target = os.path.basename(d).split("__")
        if target == "yield_pct":
            continue
        regressor = "Rank" not in fam and "NDCG" not in fam
        res = M.score_group(
            D, M.seed_files(os.path.join(d, "seeds")), hrb_m, target, regressor
        )
        rows.append(dict(model=fam, num="rich", cat="brand_scn", target=target, **res))
    return rows


def augment(cmp, rich):
    """Family rows of model_comparison with the better of grid and rich per family and setting."""
    cmp = cmp[~cmp["model"].isin(["linear bag (seed 2026)", "linear bag (20 seeds)"])]
    out = []
    for timing, rows in rich.items():
        for r in rows:
            out.append(
                dict(
                    model=r["model"],
                    timing=timing,
                    n_configs=1.0,
                    target=r["target"],
                    **{
                        k: r.get(k)
                        for k in (
                            "top1_yield",
                            "rmse_adj",
                            "spearman",
                            "top10_adj",
                            "ndcg3",
                            "ens_gain",
                            "seed_top1_sd",
                        )
                    },
                )
            )
    both = pd.concat([cmp, pd.DataFrame(out)], ignore_index=True)
    fam = both[both["n_configs"].notna()]
    n = fam.groupby(["model", "timing"])["n_configs"].sum()
    best = (
        fam.sort_values("top1_yield", ascending=False, kind="stable")
        .groupby(["model", "timing"])
        .head(1)
        .copy()
    )
    best["n_configs"] = [n[(m, t)] for m, t in zip(best["model"], best["timing"])]
    return pd.concat([both[both["n_configs"].isna()], best], ignore_index=True)


def top20_table(D, hrb_m, cmp, timing, tag, rich_rows_t, label, name):
    grid = pd.read_csv(os.path.join(C.TABLES, f"top20_{timing}_3.csv"))
    df = (
        pd.concat(
            [grid.drop(columns="rank"), pd.DataFrame(rich_rows_t)], ignore_index=True
        )
        .sort_values("top1_yield", ascending=False, kind="stable")
        .head(BT.TOP_N)
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    out = os.path.join(C.TABLES, f"top20_{timing}_{tag}.csv")
    assert not os.path.exists(out), f"exists: {out}"
    df.to_csv(out, index=False)
    ref = (
        cmp[(cmp["timing"] == timing) & cmp["model"].isin(["BLUP", "HRB"])]
        .sort_values("top1_yield", ascending=False)
        .copy()
    )
    tex = BT.table_top20(df, ref, timing, label, name)
    kind = "pre-season" if timing == "preseason" else "pre-season and in-season"
    tex = tex.replace(
        (
            f"Top-20 tuned configurations using {kind} features only"
            if timing == "preseason"
            else f"Top-20 tuned configurations using {kind} features"
        ),
        f"Top-20 configurations using {kind} features"
        + (" only" if timing == "preseason" else ""),
    ).replace(
        "Reference rows are not tuned configurations.",
        "Rich set is the feature set of Table S3, run on eight families; the rows shown are "
        "those in the top 20. Reference rows are not tuned configurations.",
    )
    return df, tex


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.tex_dir, exist_ok=True)
    cmp0 = pd.read_csv(os.path.join(C.TABLES, "model_comparison_1.csv"))
    D = M.Data()
    hrb_m = D.trial_metrics(D.hrb)
    rich = {t: rich_rows(D, hrb_m, t) for t in FOLDERS}
    cmp = augment(cmp0, rich)
    cmp_out = os.path.join(C.TABLES, f"model_comparison_{args.tag}.csv")
    assert not os.path.exists(cmp_out), f"exists: {cmp_out}"
    cmp.to_csv(cmp_out, index=False)
    rnd = float(cmp0["ndcg3_random"].dropna().mean())
    BT.REFERENCES = {"BLUP": "BLUP", "HRB": "HRB"}
    t3 = BT.table2(cmp, rnd)
    t3 = re.sub(
        r"\\caption\{.*?\}\}\n\\label\{tab:sum_per_model\}",
        lambda m: "\\caption{\\rev{" + CAPTION3.format(rnd=rnd) + "}}\n"
        "\\label{tab:sum_per_model}",
        t3,
        flags=re.S,
    )
    t3s = BT.table_by_timing(cmp, rnd)
    t3s = t3s.replace(
        "The configurations and the linear bag design were", "The configurations were"
    )
    outs = {"sum_per_model": t3, "supp_per_model": t3s}
    for timing, label, name, fn in (
        ("preseason", "tab:sum_top20_nw", "nw", "sum_top20_nw"),
        ("inseason", "tab:sum_top20_ww", "ww", "sum_top20_ww"),
    ):
        df, tex = top20_table(
            D, hrb_m, cmp, timing, args.tag, rich[timing], label, name
        )
        outs[fn] = tex
        pd.set_option("display.width", 250)
        print(timing)
        print(
            df[["rank", "model", "num", "target", "top1_yield"]]
            .round(1)
            .to_string(index=False)
        )
    for fn, tex in outs.items():
        with open(os.path.join(args.tex_dir, fn + ".tex"), "w") as fh:
            fh.write(tex)
    print("written to", args.tex_dir)


if __name__ == "__main__":
    main()
