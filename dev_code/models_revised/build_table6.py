"""Table 6 (testing trials): selected systems per setting, HRB and ex-post references.

Reads reports/tables/testing_results_2.csv (testing/score_testing_final.py) and writes the LaTeX
table to --tex-dir/performance_summary.tex (use a preview folder first).
Usage: python build_table6.py --tag testing_results_2 --tex-dir <folder>
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_tables as BT  # noqa: E402
import common as C  # noqa: E402

NAMES = {
    "Ex-post Top-1": ("Ex-post", "Top-1"),
    "Ex-post Top-5 random": ("Ex-post", "Top-5 random"),
    "CatBoost, rich set (pre-season)": (
        "AI (selected)",
        "CatBoost, rich set, pre-season",
    ),
    "CatBoost, rich set (in-season)": (
        "AI (selected)",
        "CatBoost, rich set, in-season",
    ),
    "HRB": ("HRB", "Ranking by scenario"),
}
ORDER = list(NAMES)


def table6(t):
    t = t.set_index("system")
    f = BT.f
    body = (
        "\\begin{tabular}{llrcrrrrc}\n\\hline\n"
        "Method & Strategy & \\shortstack{Average yield\\\\(kg ha$^{-1}$)} & "
        "\\shortstack{$\\Delta$ yield vs HRB\\\\(kg ha$^{-1}$, 95\\% CI)} & Wins & Ties & Losses & "
        "\\shortstack{Total\\\\trials} & Letter \\\\\n\\hline\n"
    )
    for k in ORDER:
        r = t.loc[k]
        m, s = NAMES[k]
        delta = (
            "0"
            if k == "HRB"
            else f"{r['delta_vs_hrb']:+.0f} ({r['delta_lo']:+.0f}, {r['delta_hi']:+.0f})"
        )
        body += (
            f"{m} & {s} & {f(r['mean_yield'])} & {delta} & {int(r['wins'])} & "
            f"{int(r['ties'])} & {int(r['losses'])} & {int(r['n_trials'])} & {r['letter']} \\\\\n"
        )
        if k == "Ex-post Top-5 random":
            body += "\\hline\n"
        if k == "CatBoost, rich set (in-season)":
            body += "\\hline\n"
    body += "\\hline\n\\end{tabular}\n"
    ncell = int(t["n_cells"].iloc[0])
    cap = (
        "Performance of the selected AI recommendation systems, the HRB and the ex-post references "
        "on the 345 testing trials (20 or more seen genotypes per trial). For each setting, the "
        "model with the highest validation yield (CatBoost on the rich set) was fixed and run once "
        "on the testing trials (20-seed ensembles). $\\Delta$ yield, wins, ties "
        "and losses are relative to the HRB. "
        f"Intervals are 95\\% percentile intervals from a cluster bootstrap over the {ncell} "
        "scenario-by-year cells (10,000 draws). Systems sharing a letter do not differ (95\\% interval "
        "of the paired difference in mean yield includes zero; no multiplicity adjustment)."
    )
    notes = (
        "\\textit{Note:} \\textit{Ex-post Top-1} selects the highest-yielding genotype in each trial "
        "using realized yields (upper bound, not operational). \\textit{Ex-post Top-5 random} is the "
        "expected yield of a random pick among the five highest-yielding genotypes. "
        "\\textit{HRB}: scenario-level historical mean-yield ranking."
    )
    return BT.table_wrap(cap, "tab:performance_results", body, notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    t = pd.read_csv(os.path.join(C.TABLES, args.tag + ".csv"))
    os.makedirs(args.tex_dir, exist_ok=True)
    with open(os.path.join(args.tex_dir, "performance_summary.tex"), "w") as fh:
        fh.write(table6(t))
    print("written")


if __name__ == "__main__":
    main()
