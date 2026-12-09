"""Phase 4 tables for the manuscript, from the validation and testing results.

  Table 2  sum_per_model.tex       best configuration per family and timing (validation)
  Table 3  sum_top20_nw.tex        top-20 configurations, pre-season (validation)
  Table 4  sum_top20_ww.tex        top-20 configurations, in-season (validation)
  Table 5  performance_summary.tex testing trials (HRB, ex-post, bags, comparators)

Validation = the 295 trials with 15-19 seen genotypes, 20-seed ensembles (mean
within-trial percentile rank). The top-20 are ranked by the ensemble top-1 yield in
reports/tables/models_mean_yield_2.csv and re-scored here on the same metrics as
model_comparison_1.csv. Testing numbers come from reports/tables/testing_results_1.csv.
Nothing is scored on the testing trials here.

Outputs (never overwritten): reports/tables/top20_<timing>_<tag>.csv, and the four .tex
files in --tex-dir (these replace the manuscript's earlier tables on purpose).
Usage: python build_tables.py --tag 1 --tex-dir <manuscript>/figures
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import compare_models as M  # noqa: E402

NUM_TOKENS = {
    "geo": "BASE",
    "SSURGO": "gSSURGO",
    "weather": "in-season weather",
    "GH": "GH",
    "GHplus": "GH+",
    "GHplus2": "GH++",
}
CAT_TOKENS = {
    "brand": "genotype",
    "name": "source",
    "pack": "pack",
    "scn": "scenario",
    "only": None,
}
TOP_N = 20
REFERENCES = {
    "linear bag (20 seeds)": "Linear bag (20 seeds)",
    "BLUP": "BLUP",
    "HRB": "HRB",
}


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def short_family(f):
    return f.replace("CatBoostRanker-", "CB-Rank ")


def label_num(num):
    if num == "rich":
        return "Rich set (Table S3)"
    return " + ".join(NUM_TOKENS[t] for t in num.split("+"))


def label_cat(cat):
    if cat == "none":
        return "--"
    return " + ".join(CAT_TOKENS[t] for t in cat.split("_") if CAT_TOKENS[t])


def parse_config(path, timing):
    p = path.split(os.sep)
    if p[0] == "tuning":  # stage-1 study: fixed feature sets
        return C.STAGE1_NUM_GROUP[timing], C.STAGE1_CAT_GROUP, p[-1]
    return p[3], p[4], p[5]


def top20(D, hrb_m, rank, timing, seeds):
    r = rank[(rank["timing"] == timing) & (rank["family"] != "reference")]
    r = r.sort_values("ens_top1", ascending=False, kind="stable").head(TOP_N)
    rows = []
    for k, (_, b) in enumerate(r.iterrows(), 1):
        num, cat, target = parse_config(b["model"], timing)
        regressor = "Rank" not in b["family"] and "NDCG" not in b["family"]
        res = M.score_group(
            D,
            M.seed_files(os.path.join(seeds, b["model"])),
            hrb_m,
            target,
            regressor,
        )
        rows.append(
            dict(rank=k, model=b["family"], num=num, cat=cat, target=target, **res)
        )
        print(timing, k, b["family"], round(res["top1_yield"], 1), flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------------
def f(x, nd=0):
    if pd.isna(x):
        return "--"
    return f"{0.0 if round(x, nd) == 0 else x:.{nd}f}"


def table_wrap(caption, label, body, notes=None):
    notes_tex = ""
    if notes:
        notes_tex = (
            "\\begin{tablenotes}\n\\footnotesize\n\\item[]\n"
            + notes
            + "\n\\end{tablenotes}\n"
        )
    return (
        "\\begin{table}[htbp]\n\\centering\n"
        f"\\caption{{\\rev{{{caption}}}}}\n\\label{{{label}}}\n\\scriptsize\n"
        "\\renewcommand{\\arraystretch}{1.1}\n\\begin{threeparttable}\n"
        f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n{body}\\end{{adjustbox}}\n"
        f"{notes_tex}\\end{{threeparttable}}\n\\end{{table}}\n"
    )


def table_by_timing(cmp, rnd):
    head = (
        "\\begin{tabular}{lccrrrrrrr}\n\\hline\n"
        "Model & \\shortstack[c]{Configs\\\\evaluated} & \\shortstack[c]{Target\\\\(best config)} & "
        "\\shortstack[c]{Average yield\\\\(kg ha$^{-1}$)} & \\shortstack[c]{RMSE\\\\adjusted} & "
        "\\shortstack[c]{Spearman\\\\$\\rho$} & \\shortstack[c]{Top-10\\\\adjusted} & "
        "NDCG@3 & \\shortstack[c]{Ensemble\\\\gain} & \\shortstack[c]{Seed\\\\SD} \\\\\n"
    )
    out = head
    for timing, title in (("preseason", "Pre-season"), ("inseason", "In-season")):
        d = cmp[cmp["timing"] == timing]
        fam = d[d["n_configs"].notna()].sort_values("top1_yield", ascending=False)
        ref = d[d["n_configs"].isna()].sort_values("top1_yield", ascending=False)
        ref = ref[ref["model"].isin(REFERENCES)]
        ref = ref.assign(model=ref["model"].map(REFERENCES))
        out += (
            f"\\hline\n\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\\n\\hline\n"
        )
        for _, r in fam.iterrows():
            out += (
                f"{esc(short_family(r['model']))} & {int(r['n_configs'])} & {esc(r['target'])} & "
                f"{f(r['top1_yield'])} & {f(r['rmse_adj'], 1)} & {f(r['spearman'], 3)} & "
                f"{f(r['top10_adj'], 3)} & {f(r['ndcg3'], 3)} & {f(r['ens_gain'], 1)} & "
                f"{f(r['seed_top1_sd'], 1)} \\\\\n"
            )
        out += "\\hline\n"
        for _, r in ref.iterrows():
            out += (
                f"{esc(r['model'])} & -- & -- & {f(r['top1_yield'])} & -- & {f(r['spearman'], 3)} & "
                f"{f(r['top10_adj'], 3)} & {f(r['ndcg3'], 3)} & {f(r['ens_gain'], 1)} & "
                f"{f(r['seed_top1_sd'], 1)} \\\\\n"
            )
    out += "\\hline\n\\end{tabular}\n"
    cap = (
        "Best configuration of each model family, by information setting (pre-season and in-season), on the 295 validation "
        "trials (15 to 19 seen genotypes per trial). Models are 20-seed ensembles; the best "
        "configuration is the one with the highest ensemble yield of the top-ranked genotype among "
        "the configurations evaluated. Average yield is the observed yield of the top-ranked "
        "genotype, averaged over trials. RMSE adjusted is the RMSE after centring errors within "
        "each trial, on the scale of the target (kg ha$^{-1}$ for yield and yield gap; relative "
        "units for relative yield), for regression models only. Spearman $\\rho$, the "
        "chance-adjusted Top-10 overlap and NDCG@3 are per-trial averages. "
        f"Ensemble gain is the yield of the 20-seed ensemble minus the mean yield of a single seed; "
        "seed SD is the standard deviation of the single-seed yield over the 20 seeds. "
        f"The random baseline of NDCG@3 is {rnd:.3f}. The configurations and the linear bag design "
        "were chosen on these same trials, so these values are optimistic."
    )
    return table_wrap(cap, "tab:supp_per_model", out)


def table2(cmp, rnd):
    """One row per model family: its best configuration over both information settings."""
    head = (
        "\\begin{tabular}{lcccrrrrrrr}\n\\hline\n"
        "Model & \\shortstack[c]{Configurations\\\\evaluated} & \\shortstack[c]{Setting\\\\(best config)} & "
        "\\shortstack[c]{Target\\\\(best config)} & \\shortstack[c]{Average yield\\\\(kg ha$^{-1}$)} & "
        "\\shortstack[c]{RMSE\\\\adjusted} & \\shortstack[c]{Spearman\\\\$\\rho$} & "
        "\\shortstack[c]{Top-10\\\\adjusted} & NDCG@3 & \\shortstack[c]{Ensemble\\\\gain} & "
        "\\shortstack[c]{Seed\\\\SD} \\\\\n\\hline\n"
    )
    setting = {"preseason": "pre", "inseason": "in"}
    fam = cmp[cmp["n_configs"].notna()]
    total = fam.groupby("model")["n_configs"].sum()
    best = fam.sort_values("top1_yield", ascending=False).groupby("model").head(1)
    best = best.sort_values("top1_yield", ascending=False)
    out = head
    for _, r in best.iterrows():
        out += (
            f"{esc(short_family(r['model']))} & {int(total[r['model']])} & {setting[r['timing']]} & "
            f"{esc(r['target'])} & {f(r['top1_yield'])} & {f(r['rmse_adj'], 1)} & "
            f"{f(r['spearman'], 3)} & {f(r['top10_adj'], 3)} & {f(r['ndcg3'], 3)} & "
            f"{f(r['ens_gain'], 1)} & {f(r['seed_top1_sd'], 1)} \\\\\n"
        )
    out += "\\hline\n"
    ref = cmp[cmp["model"].isin(REFERENCES)]
    ref = ref.assign(model=ref["model"].map(REFERENCES))
    ref = ref.sort_values("top1_yield", ascending=False).groupby("model").head(1)
    for _, r in ref.sort_values("top1_yield", ascending=False).iterrows():
        out += (
            f"{esc(r['model'])} & -- & {setting[r['timing']]} & -- & {f(r['top1_yield'])} & -- & "
            f"{f(r['spearman'], 3)} & {f(r['top10_adj'], 3)} & {f(r['ndcg3'], 3)} & "
            f"{f(r['ens_gain'], 1)} & {f(r['seed_top1_sd'], 1)} \\\\\n"
        )
    out += "\\hline\n\\end{tabular}\n"
    cap = (
        "Summary of performance for each machine learning model family across its evaluated "
        "configurations (pre-season and in-season together). Results are reported for the "
        "best-performing configuration of each family, on the 295 validation trials (15 to 19 seen "
        "genotypes per trial); Setting indicates whether that configuration uses pre-season (pre) or "
        "in-season (in) features. Models are 20-seed ensembles, and the best configuration is the one "
        "with the highest ensemble yield of the top-ranked genotype. Average yield is the observed "
        "yield of the top-ranked genotype, averaged over trials. RMSE adjusted is the RMSE after "
        "centring errors within each trial, on the scale of each model's target (kg ha$^{-1}$ for yield "
        "and yield gap; relative units for relative yield), for regression models only. Spearman "
        "$\\rho$, the chance-adjusted Top-10 overlap and NDCG@3 are per-trial averages. Ensemble gain is "
        "the yield of the 20-seed ensemble minus the mean yield of a single seed; seed SD is the "
        "standard deviation of the single-seed yield over the 20 seeds. The random baseline of NDCG@3 "
        f"is {rnd:.3f}. Results by setting are in Table~\\ref{{tab:supp_per_model}}. The configurations "
        "and the linear bag design were chosen on these same trials, so these values are optimistic."
    )
    return table_wrap(cap, "tab:sum_per_model", out)


def table_top20(df, ref, timing, label, name):
    body = (
        "\\begin{tabular}{rllllrrrrr}\n\\hline\n"
        "Rank & Model & Numerical & Categorical & Target & "
        "\\shortstack{Avg yield\\\\(kg ha$^{-1}$)} & \\shortstack{RMSE\\\\adjusted} & "
        "\\shortstack{Spearman\\\\$\\rho$} & \\shortstack{Top-10\\\\adjusted} & NDCG@3 \\\\\n\\hline\n"
    )
    for _, r in df.iterrows():
        body += (
            f"{r['rank']} & {esc(short_family(r['model']))} & {esc(label_num(r['num']))} & "
            f"{esc(label_cat(r['cat']))} & {esc(r['target'])} & {f(r['top1_yield'])} & "
            f"{f(r['rmse_adj'], 1)} & {f(r['spearman'], 3)} & {f(r['top10_adj'], 3)} & "
            f"{f(r['ndcg3'], 3)} \\\\\n"
        )
    body += "\\hline\n"
    for _, r in ref.iterrows():
        body += (
            f"-- & {esc(r['model'])} & \\multicolumn{{3}}{{l}}{{reference}} & {f(r['top1_yield'])} & "
            f"-- & {f(r['spearman'], 3)} & {f(r['top10_adj'], 3)} & {f(r['ndcg3'], 3)} \\\\\n"
        )
    body += "\\hline\n\\end{tabular}\n"
    kind = (
        "pre-season features only"
        if timing == "preseason"
        else "pre-season and in-season features"
    )
    cap = (
        f"Top-20 tuned configurations using {kind}, ranked by average yield on the 295 validation "
        "trials (15 to 19 seen genotypes). Values are for 20-seed ensembles. Average yield is the "
        "observed yield of the top-ranked genotype, averaged over trials. RMSE adjusted is on the "
        "scale of the target, after centring within trial, for regression models only. Spearman "
        "$\\rho$, chance-adjusted Top-10 overlap and NDCG@3 are per-trial averages. The "
        "configurations were selected on these same trials, so the values are optimistic. "
        "Reference rows are not tuned configurations."
    )
    return table_wrap(cap, label, body)


def table5(t):
    names = {
        "Ex-post Top-1": ("Ex-post", "Top-1"),
        "Ex-post Top-5 random": ("Ex-post", "Top-5 random"),
        "Random pick": ("Reference", "Random genotype (expected)"),
        "Linear bag (pre-season)": ("AI (chosen)", "Linear bag, pre-season"),
        "Linear bag (in-season)": ("AI (chosen)", "Linear bag, in-season"),
        "XGBoost-NDCG (pre-season)": ("AI (comparator)", "XGBoost-NDCG, pre-season"),
        "MLP-128x64 (in-season)": ("AI (comparator)", "MLP-128x64, in-season"),
        "HRB": ("HRB", "Ranking by scenario"),
    }
    order = [
        "Ex-post Top-1",
        "Ex-post Top-5 random",
        "Linear bag (pre-season)",
        "Linear bag (in-season)",
        "XGBoost-NDCG (pre-season)",
        "MLP-128x64 (in-season)",
        "HRB",
        "Random pick",
    ]
    t = t.set_index("system")
    body = (
        "\\begin{tabular}{llrcrrrrc}\n\\hline\n"
        "Method & Strategy & \\shortstack{Average yield\\\\(kg ha$^{-1}$)} & "
        "\\shortstack{$\\Delta$ yield vs HRB\\\\(kg ha$^{-1}$, 95\\% CI)} & Wins & Ties & Losses & "
        "\\shortstack{Total\\\\trials} & Letter \\\\\n\\hline\n"
    )
    for k in order:
        r = t.loc[k]
        m, s = names[k]
        if k == "HRB":
            delta = "0"
        else:
            delta = (
                f"{r['delta_vs_hrb']:+.0f} ({r['delta_lo']:+.0f}, {r['delta_hi']:+.0f})"
            )
        body += (
            f"{m} & {s} & {f(r['mean_yield'])} & {delta} & {int(r['wins'])} & "
            f"{int(r['ties'])} & {int(r['losses'])} & {int(r['n_trials'])} & {r['letter']} \\\\\n"
        )
        if k in ("Ex-post Top-5 random", "MLP-128x64 (in-season)"):
            body += "\\hline\n"
    body += "\\hline\n\\end{tabular}\n"
    ncell = int(t["n_cells"].iloc[0])
    cap = (
        "Performance of the chosen AI recommendation systems, two pre-declared comparators, the HRB "
        "and reference strategies on the 345 testing trials (20 or more seen genotypes per trial). "
        "The AI models were selected on the validation trials, fixed, and run once on the testing "
        "trials (20-seed ensembles). $\\Delta$ yield, wins, ties and losses are relative to the HRB. "
        f"Intervals are 95\\% percentile intervals from a cluster bootstrap over the {ncell} "
        "scenario-by-year cells (10,000 draws). Systems sharing a letter do not differ (95\\% interval "
        "of the paired difference in mean yield includes zero; no multiplicity adjustment)."
    )
    notes = (
        "\\textit{Note:} \\textit{Ex-post Top-1} selects the highest-yielding genotype in each trial "
        "using realized yields (upper bound, not operational). \\textit{Ex-post Top-5 random} is the "
        "expected yield of a random pick among the five highest-yielding genotypes. "
        "\\textit{Random genotype} is the expected yield of a random pick among the seen genotypes. "
        "\\textit{HRB}: scenario-level historical mean-yield ranking."
    )
    return table_wrap(cap, "tab:performance_results", body, notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    outs = {
        t: os.path.join(C.TABLES, f"top20_{t}_{args.tag}.csv")
        for t in ("preseason", "inseason")
    }
    tex = {
        n: os.path.join(args.tex_dir, n + ".tex")
        for n in (
            "sum_per_model",
            "supp_per_model",
            "sum_top20_nw",
            "sum_top20_ww",
            "performance_summary",
        )
    }
    cmp = pd.read_csv(os.path.join(C.TABLES, "model_comparison_1.csv"))
    testing = pd.read_csv(os.path.join(C.TABLES, "testing_results_1.csv"))
    rank = pd.read_csv(M.RANKING)
    rank = rank[
        ~rank["model"].str.endswith("yield_pct")  # target not used
        & ~rank["model"].str.contains("GHplus")  # extended-GH tests, not retained
        & ~rank["model"]
        .str.split("/")
        .str[-1]
        .str.contains("__")  # training-set variants
    ]
    seeds = os.path.join(C.RESULTS, "seeds")
    D = M.Data()
    hrb_m = D.trial_metrics(D.hrb)
    done = {t: os.path.exists(p) for t, p in outs.items()}
    tops = {
        t: pd.read_csv(outs[t]) if done[t] else top20(D, hrb_m, rank, t, seeds)
        for t in outs
    }
    for t, df in tops.items():
        if not done[t]:
            df.to_csv(outs[t], index=False)
    rnd = float(cmp["ndcg3_random"].dropna().mean())
    ref = {
        t: cmp[(cmp["timing"] == t) & cmp["model"].isin(REFERENCES)]
        .assign(model=lambda d: d["model"].map(REFERENCES))
        .sort_values("top1_yield", ascending=False)
        for t in outs
    }
    with open(tex["sum_per_model"], "w") as fh:
        fh.write(table2(cmp, rnd))
    with open(tex["supp_per_model"], "w") as fh:
        fh.write(table_by_timing(cmp, rnd))
    with open(tex["sum_top20_nw"], "w") as fh:
        fh.write(
            table_top20(
                tops["preseason"],
                ref["preseason"],
                "preseason",
                "tab:sum_top20_nw",
                "nw",
            )
        )
    with open(tex["sum_top20_ww"], "w") as fh:
        fh.write(
            table_top20(
                tops["inseason"], ref["inseason"], "inseason", "tab:sum_top20_ww", "ww"
            )
        )
    with open(tex["performance_summary"], "w") as fh:
        fh.write(table5(testing))
    print("written:", *tex.values(), sep="\n  ")


if __name__ == "__main__":
    main()
