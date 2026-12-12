"""Feature importance by feature set for the selected CatBoost models.

Input: results/testing_trials/catboost_importance_{pre,in}/importance_*.parquet (per-feature mean
share over the leave-one-year-out folds, already computed; no model is run). Shares are summed by
feature set (GH, GH+, BASE, soil, weather, genotype name and scenario). Panels are sized for half the text width, so the labels stay readable in the paper.

Output (new, never overwritten): reports/figures/<tag>/ (PDF, PNG)
Usage: python dev_code/figure/plot_group_importance.py --tag importance_groups_1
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
SETS = {
    "Genotype and scenario (categorical)": "Categorical features",
    "Weather": "Weather",
}
GH = {"gh_scn_mean_yield_kg_ha", "gh_scn_mean_yield_gap"}
SOIL = {"nccpi3soy", "nccpi3all", "nccpi3corn", "aws0_150", "soc0_20"}
BASE = {"rm", "plant_doy", "lat", "lon", "rm_x_lat", "n_candidates"}
COLORS = {
    "GH": "#2a7f47",
    "GH+": "#356a99",
    "BASE": "#7f7f7f",
    "gSSURGO": "#a0522d",
    "Weather": "#9b59b6",
    "Categorical features": "#d62728",
}


def feature_set(feature, group):
    """Feature set (as defined in the Methods) of one model input."""
    if group in SETS:
        return SETS[group]
    base = re.sub(r"^(rel_|z_)", "", feature)
    if base in GH:
        return "GH"
    if base in SOIL:
        return "gSSURGO"
    if base in BASE:
        return "BASE"
    return "GH+"


def shares(season):
    df = pd.read_parquet(
        os.path.join(
            REPO,
            "results",
            "testing_trials",
            f"catboost_importance_{season}",
            f"importance_{season}.parquet",
        )
    )
    df["set"] = [feature_set(f, g) for f, g in zip(df["feature"], df["group"])]
    g = df.groupby("set")["mean"].sum()
    return (g / g.sum() * 100).sort_values()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(REPO, "reports", "figures", args.tag)
    os.makedirs(out)
    for season, name in (
        ("pre", "feature_importance_groups_preseason"),
        ("in", "feature_importance_groups_inseason"),
    ):
        g = shares(season)
        fig, ax = plt.subplots(figsize=(3.6, 0.3 * len(g) + 0.9))
        ax.barh(
            range(len(g)),
            g.to_numpy(),
            color=[COLORS[k] for k in g.index],
            edgecolor="black",
            linewidth=0.4,
        )
        for i, v in enumerate(g.to_numpy()):
            ax.text(v + 0.4, i, f"{v:.0f}%", va="center", fontsize=8)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g.index, fontsize=8)
        ax.set_xlim(0, 75)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("Importance (% of total)", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", name)
        print(g.round(1).to_string())


if __name__ == "__main__":
    main()
