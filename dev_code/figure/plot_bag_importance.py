"""Feature-importance figures of the linear bag (pre-season and in-season).

Replaces feature_importance_no_weather_winner.pdf and feature_importance_with_weather_winner.pdf.
Input: results/testing_trials/importance2_{pre,in}/importance_*.parquet (testing/bag_importance.py):
the mean share of absolute standardised coefficients over the 400 members, per leave-one-year-out
fold; bars show the mean over the 5 folds and error bars the SD across folds. A feature-group
summary (sum of the feature shares) is written to a CSV for the text.

Output (new, never overwritten): reports/figures/<tag>/ (PDF, PNG) and
reports/tables/bag_importance_groups_<n>.csv
Usage: python dev_code/figure/plot_bag_importance.py --tag importance_1
"""

from __future__ import annotations

import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLORS = {
    "Genotype history (GH)": "#2a7f47",
    "Mixed-model effects": "#356a99",
    "History summaries": "#8c564b",
    "Head-to-head records": "#e377c2",
    "History in similar trials": "#17becf",
    "Similar and nearby environments": "#bcbd22",
    "Site, soil and maturity": "#7f7f7f",
    "Weather": "#9b59b6",
    "Genotype and scenario (categorical)": "#d62728",
}
COLORS.update(
    {
        "GH+: response and stability": "#1f77b4",
        "GH+: mixed-model effects": "#356a99",
        "GH+: history summaries": "#8c564b",
        "GH+: head-to-head records": "#e377c2",
        "GH+: history in similar trials": "#17becf",
        "GH+: similar and nearby environments": "#bcbd22",
        "BASE and gSSURGO": "#7f7f7f",
    }
)
LEGEND = {
    "Genotype history (GH)": "GH variables",
    "Genotype and scenario (categorical)": "Genotype identifier and scenario",
}
BASE = {
    "product_brand": "Genotype identifier (categorical)",
    "scenario": "Scenario (categorical)",
    "gh_rmband_resid": "Effect among genotypes of similar maturity",
    "gh_simenv_eb_resid": "Effect in similar environments",
    "gh_fw_slope_eb": "Shrunk response slope",
    "gh_fw_slope": "Response slope",
    "gh_sd_resid": "Yield stability (SD)",
    "gh_eb_yield_gap": "Shrunk yield gap",
    "gh_loc_mean_yield": "Location mean yield",
    "h_locs": "History: locations",
    "gh_scn_mean_yield_kg_ha": "Mean yield",
    "gh_scn_mean_yield_gap": "Mean yield gap",
    "gh_eb_resid": "Shrunk genotype effect",
    "gh_all_eb_resid": "Shrunk effect, all scenarios",
    "gh_recent_resid": "Recent-year effect",
    "gh_n_obs": "Observations",
    "gh_n_years": "Years",
    "mm_g": "Mixed model: genotype",
    "mm_gs": "Mixed model: genotype x scenario",
    "mm_gsy": "Mixed model: genotype x scenario x year",
    "mm_adapt": "Mixed model: adaptation",
    "h_pct": "History: mean within-trial percentile",
    "h_top3": "History: top-third frequency",
    "h_n": "History: observations",
    "h_years": "History: years",
    "sim_env": "Similar environments",
    "sim_wx": "Similar weather",
    "v_age": "Genotype age (years since first tested)",
    "v_first": "Year genotype first tested",
    "v_last": "Year genotype last tested",
    "mz_g": "Mixed model (z-scores): genotype",
    "mz_gs": "Mixed model (z-scores): genotype x scenario",
    "mz_adapt": "Mixed model (z-scores): adaptation",
    "mn_gs": "Mixed model (normal scores): genotype x scenario",
    "mm_light": "Mixed model (light shrinkage): genotype x scenario x year",
    "rec_1": "Recent performance (half-life 1 year)",
    "rec_3": "Recent performance (half-life 3 years)",
    "loc_dev": "Genotype deviation at the location",
    "loc_n": "Genotype trials at the location",
    "h_scn_years": "History: years in the scenario",
    "h_scn_n": "History: observations in the scenario",
    "h2h": "Head-to-head",
    "h2h_scn": "Head-to-head, scenario",
    "rm": "Relative maturity",
    "plant_doy": "Planting date",
    "lat": "Latitude",
    "lon": "Longitude",
    "rm_x_lat": "Relative maturity x latitude",
    "n_candidates": "Candidates in the trial",
}
PREFIX = {"rel_": " (relative)", "z_": " (z-score)"}


GH_BASIC = {"gh_scn_mean_yield_kg_ha", "gh_scn_mean_yield_gap"}
SITE = {
    "rm",
    "plant_doy",
    "lat",
    "lon",
    "rm_x_lat",
    "n_candidates",
    "aws0_150",
    "soc0_20",
    "nccpi3soy",
    "nccpi3all",
    "nccpi3corn",
}


def regroup(feature, group):
    """Groups of Table S3 (the same sets as plot_group_importance.py).

    GH is only the two basic variables. rm_x_lat and n_candidates (and the rel_/z_ versions of
    the BASE variables) count as BASE; blend_base is a mean of GH+ scores, so it is GH+.
    """
    if group in ("Genotype and scenario (categorical)", "Weather"):
        return group
    b = re.sub(r"^(rel_|z_)", "", feature)
    if b in GH_BASIC:
        return "Genotype history (GH)"
    if b in SITE:
        return "BASE and gSSURGO"
    if b.startswith("gh_"):
        return "GH+: response and stability"
    if b.startswith(("mm_", "mz_", "mn_", "blup_", "blend_")):
        return "GH+: mixed-model effects"
    if b.startswith("h2h"):
        return "GH+: head-to-head records"
    if b.startswith("hh_"):
        return "GH+: history in similar trials"
    if b.startswith(("sim_", "near_")):
        return "GH+: similar and nearby environments"
    if b.startswith(("h_", "v_", "rec_", "loc_")):
        return "GH+: history summaries"
    raise ValueError(feature)


def pretty(name):
    suffix, base = "", name
    for p, t in PREFIX.items():
        if base.startswith(p):
            base, suffix = base[len(p) :], t
    return BASE.get(base, base.replace("_", " ")) + suffix


def render(df, out, name, top_n=20, xlabel=None):
    top = df.sort_values("mean", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(top))))
    ax.barh(
        range(len(top)),
        top["mean"].to_numpy() * 100,
        xerr=top["std"].to_numpy() * 100,
        color=[COLORS[g] for g in top["group"]],
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([pretty(f) for f in top["feature"]], fontsize=9)
    ax.set_xlabel(
        xlabel or "Importance (% of coefficient weight, mean over LOYO folds)"
    )
    ax.grid(axis="x", alpha=0.3)
    used = [g for g in COLORS if g in set(top["group"])]
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[g]) for g in used],
        labels=[LEGEND.get(g, g) for g in used],
        loc="lower right",
        fontsize=8,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--catboost",
        action="store_true",
        help="importance of the selected CatBoost models (testing/catboost_importance.py)",
    )
    args = ap.parse_args()
    out = os.path.join(REPO, "reports", "figures", args.tag)
    os.makedirs(out)
    groups = []
    for season, name in (
        ("pre", "feature_importance_no_weather_winner"),
        ("in", "feature_importance_with_weather_winner"),
    ):
        folder = ("catboost_importance_" if args.catboost else "importance2_") + season
        df = pd.read_parquet(
            os.path.join(
                REPO,
                "results",
                "testing_trials",
                folder,
                f"importance_{season}.parquet",
            )
        )
        if args.catboost:
            df["group"] = [regroup(f, g) for f, g in zip(df["feature"], df["group"])]
        render(
            df,
            out,
            name,
            xlabel=(
                "Importance (% of prediction-value change, mean over LOYO folds)"
                if args.catboost
                else None
            ),
        )
        g = df.groupby("group")["mean"].sum()
        g = (g / g.sum()).rename("share").reset_index().assign(season=season)
        groups.append(g)
    csv = os.path.join(
        REPO, "reports", "tables", f"bag_importance_groups_{args.tag}.csv"
    )
    assert not os.path.exists(csv)
    pd.concat(groups).to_csv(csv, index=False)
    print(pd.concat(groups).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
