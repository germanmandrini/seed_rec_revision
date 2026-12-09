"""Supplementary tables for the manuscript (regional summary, weather gain, per scenario
x year summary), from the data, the validation comparison and the testing breakdown.

  regional_summary.tex       trials per scenario: total, validation, testing, years
  weather_gain.tex           best configuration per family with and without in-season
                             weather, on the 295 validation trials (and the selected model on the
                             345 testing trials)
  scenario_year_summary.tex  testing trials per scenario x year (selected pre-season model)

Scenario labels follow the manuscript: MDK is the Northern Plains (NP) and WEST the
Central Plains (CP). Nothing is scored here.

Outputs (replace the manuscript's earlier files on purpose): --tex-dir/*.tex
Usage: python build_supp_tables.py --tex-dir <manuscript>/figures
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

LABEL = {"MDK": "NP", "WEST": "CP"}
REGION = {
    "CCB": "Central Corn Belt (CCB)",
    "DS": "Deep South (DS)",
    "EC": "East Coast (EC)",
    "ECB": "Eastern Corn Belt (ECB)",
    "GL": "Great Lakes (GL)",
    "NP": "Northern Plains (NP)",
    "MS": "Mid South (MS)",
    "NCB": "Northern Corn Belt (NCB)",
    "CP": "Central Plains (CP)",
}
REGION_ORDER = ["CCB", "DS", "EC", "ECB", "GL", "NP", "MS", "NCB", "CP"]


def relabel(s):
    reg, mat = s.split("_")
    return f"{LABEL.get(reg, reg)}_{mat}"


def esc(s):
    return str(s).replace("_", r"\_")


def wrap(caption, label, body, width=r"\textwidth", size=r"\small"):
    return (
        f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{\\rev{{{caption}}}}}\n"
        f"\\label{{{label}}}\n{size}\n\\renewcommand{{\\arraystretch}}{{1.1}}\n"
        f"\\begin{{adjustbox}}{{max width={width}}}\n{body}\\end{{adjustbox}}\n\\end{{table}}\n"
    )


def regional(df, val, test):
    df = df[df["scenario"].notna()]
    tr = df.groupby(["scenario", "id_trial", "year"]).agg(
        n=("product_brand", "nunique")
    )
    tr = tr.reset_index()
    g = tr.groupby("scenario").agg(
        trials=("id_trial", "nunique"),
        years=("year", "nunique"),
        avg_geno=("n", "mean"),
    )
    g["rm_lo"] = df.groupby("scenario")["rm"].min()
    g["rm_hi"] = df.groupby("scenario")["rm"].max()
    g["val"] = val.groupby("scenario")["id_trial"].nunique()
    g["test"] = test.groupby("scenario")["id_trial"].nunique()
    g["avg_seen_test"] = (
        test.groupby(["scenario", "id_trial"]).size().groupby("scenario").mean()
    )
    g = g.fillna({"val": 0, "test": 0})
    g.index = [relabel(s) for s in g.index]
    rows = []
    for k, reg in enumerate(REGION_ORDER):
        for mat in ("early", "late"):
            s = f"{reg}_{mat}"
            if s not in g.index:
                continue
            r = g.loc[s]
            rows.append((2 * k + (mat == "late") + 1, reg, mat, r))
    body = (
        "\\begin{tabular}{cllccccccc}\n\\hline\n"
        "Scenario & Region & Maturity & RM & \\shortstack[c]{Total\\\\trials} & "
        "\\shortstack[c]{Validation\\\\trials} & \\shortstack[c]{Testing\\\\trials} & Years & "
        "\\shortstack[c]{Avg genotypes\\\\per trial} & "
        "\\shortstack[c]{Avg seen genotypes\\\\per testing trial} \\\\\n\\hline\n"
    )
    for i, (n, reg, mat, r) in enumerate(rows, 1):
        seen = f"{r['avg_seen_test']:.0f}" if r["test"] > 0 else "-"
        body += (
            f"{i} & {REGION[reg]} & {mat.capitalize()} & {r['rm_lo']:.1f} - {r['rm_hi']:.1f} & "
            f"{int(r['trials'])} & {int(r['val'])} & {int(r['test'])} & {int(r['years'])} & "
            f"{r['avg_geno']:.0f} & {seen} \\\\\n"
        )
    body += (
        "\\hline\n\\multicolumn{4}{c}{\\textbf{Total}} & "
        f"\\textbf{{{int(g['trials'].sum())}}} & \\textbf{{{int(g['val'].sum())}}} & "
        f"\\textbf{{{int(g['test'].sum())}}} & & & \\\\\n\\hline\n\\end{{tabular}}\n"
    )
    cap = (
        "Summary of trial counts and genotype representation by scenario (region $\\times$ "
        "maturity group). Validation trials are the trials with 15 to 19 seen genotypes, used to "
        "tune and select the models; testing trials are those with 20 or more seen genotypes, used "
        "once for the final comparison. Trials with fewer than 15 seen genotypes are used for "
        "training only. RM is the range of relative maturity of the trials in the scenario. "
        "Genotypes per trial counts all genotypes evaluated in a trial."
    )
    return wrap(cap, "tab:regional_summary", body)


def weather_gain(cmp, testing):
    d = cmp[cmp["n_configs"].notna()].copy()
    hrb = cmp.loc[cmp["model"] == "HRB", "top1_yield"].iloc[0]
    d["top1_delta"] = d["top1_delta"].fillna(d["top1_yield"] - hrb)  # rich-set rows
    pre = d[d["timing"] == "preseason"].set_index("model")["top1_delta"]
    inn = d[d["timing"] == "inseason"].set_index("model")["top1_delta"]
    names = sorted(
        set(pre.index) | set(inn.index),
        key=lambda m: -max(inn.get(m, -1e9), pre.get(m, -1e9)),
    )
    body = (
        "\\begin{tabular}{lccc}\n\\hline\n"
        "\\shortstack[c]{Model} & \\shortstack[c]{Best $\\Delta$ yield with\\\\weather (kg ha$^{-1}$)} & "
        "\\shortstack[c]{Best $\\Delta$ yield without\\\\weather (kg ha$^{-1}$)} & "
        "\\shortstack[c]{Weather gain\\\\(kg ha$^{-1}$)} \\\\\n\\hline\n"
    )

    def fmt(x):
        return "--" if pd.isna(x) else f"{x:+.1f}"

    for m in names:
        a, b = inn.get(m, np.nan), pre.get(m, np.nan)
        gain = a - b if not (pd.isna(a) or pd.isna(b)) else np.nan
        body += f"{esc(m.replace('CatBoostRanker-', 'CB-Rank '))} & {fmt(a)} & {fmt(b)} & {fmt(gain)} \\\\\n"
    body += "\\hline\n\\end{tabular}\n"
    t = testing.set_index("system")
    a, b = (
        t.loc["CatBoost, rich set (in-season)", "delta_vs_hrb"],
        t.loc["CatBoost, rich set (pre-season)", "delta_vs_hrb"],
    )
    cap = (
        "Best $\\Delta$ yield achieved by each model family with and without in-season weather "
        "information, on the 295 validation trials. $\\Delta$ yield is the yield of the top-ranked "
        "genotype of the best 20-seed ensemble minus that of the HRB; the best configuration (over all "
        "feature sets) is chosen separately for each family and information setting, on the same "
        "trials, so the values are optimistic. Families with no entry for one setting were not run "
        f"for it. On the 345 testing trials the selected CatBoost model on the rich set gains {a:+.0f} kg ha$^{{-1}}$ with in-season weather "
        f"and {b:+.0f} kg ha$^{{-1}}$ without."
    )
    return wrap(cap, "tab:weather_gain", body, size=r"\small")


def scenario_year(cells):
    cells = cells.copy()
    cells["scenario"] = cells["scenario"].map(relabel)
    cells = cells[cells["year"] != 2021].sort_values(["scenario", "year"])
    body = (
        "\\begin{tabular}{llcccccccc}\n\\hline\nScenario & Year & $n_{\\text{trials}}$ & Benchmark & AI & "
        "\\shortstack{Ex-post\\\\Top-1} & $\\Delta$ yield$_{\\text{ML}}$ & Headroom & "
        "$\\rho_{\\text{train-test}}$ & $n_{\\text{genotypes}}$ \\\\\n\\hline\n"
    )
    for _, r in cells.iterrows():
        body += (
            f"{esc(r['scenario'])} & {int(r['year'])} & {int(r['n_trials'])} & {r['hrb']:.0f} & "
            f"{r['bag_pre']:.0f} & {r['top1']:.0f} & {r['d_pre']:+.0f} & {r['headroom']:+.0f} & "
            f"{r['rho']:.2f} & {int(r['n_genotypes'])} \\\\\n"
        )
    body += "\\hline\n\\end{tabular}\n"
    one = pd.read_csv(os.path.join(C.TABLES, "testing_cells_2.csv"))
    one = one[one["year"] == 2021]
    cap = (
        "Per (scenario $\\times$ testing year) summary on the 345 testing trials. The three yield "
        "columns (Benchmark, AI, Ex-post Top-1) are the mean realized yields obtained by each "
        "recommendation strategy across the trials in that (scenario, year) cell, and correspond to "
        "the strategies defined in Table~\\ref{tab:performance_results}; AI is the selected pre-season "
        "model (CatBoost on the rich set, 20-seed ensemble). $\\Delta$ yield$_{\\text{ML}}$ = AI $-$ Benchmark; Headroom = Ex-post "
        "Top-1 $-$ Benchmark; $n_{\\text{trials}}$ is the number of testing trials in each cell; "
        "$\\rho_{\\text{train-test}}$ = Spearman rank correlation between the mean yield of "
        "genotypes in the training years and their mean yield in the testing trials of the cell, "
        "over the $n_{\\text{genotypes}}$ genotypes observed in both. Yields are in kg ha$^{-1}$. "
        f"The 2021 fold has {int(one['n_trials'].sum())} testing trial and is omitted."
    )
    return wrap(
        cap, "tab:scenario_year_summary", body, width=r"0.8\textwidth", size=r"\small"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    df, val, _ = C.load_data(verbose=False)
    test = C.reserved_trials(df)
    cmp = pd.read_csv(os.path.join(C.TABLES, "model_comparison_8.csv"))
    testing = pd.read_csv(os.path.join(C.TABLES, "testing_results_3.csv"))
    cells = pd.read_csv(os.path.join(C.TABLES, "testing_cells_2.csv"))
    out = {
        "regional_summary": regional(df, val, test),
        "weather_gain": weather_gain(cmp, testing),
        "scenario_year_summary": scenario_year(cells),
    }
    for n, tex in out.items():
        with open(os.path.join(args.tex_dir, n + ".tex"), "w") as fh:
            fh.write(tex)
    print("written:", *out, sep="\n  ")


if __name__ == "__main__":
    main()
