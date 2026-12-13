"""Manuscript figures for the testing trials, regenerated for the selected AI system.

Rewrites of the figures of the earlier version (seed_rec_article/scripts/
plot_scenario_diagnostics.py, plot_trial_headroom_vs_delta.py, plot_yield_per_year.py and the
pred-vs-observed figure whose function was missing there), with the same layout, for the
pre-season linear bag (20-seed ensemble) on the 345 testing trials:

  yield_per_scenario_combined, scenario_similarity, headroom_vs_stability,
  yields_vs_ranking_corr, trial_headroom_vs_delta, yield_per_year, pred_vs_observed

Inputs: results/testing_trials/predictions_tidy.parquet and reports/tables/testing_cells_1.csv.
The 2021 fold (one testing trial) is left out of the per-year and stability figures.
Scenario labels follow the manuscript (MDK = NP, WEST = CP).

Output (a new folder, never overwritten): reports/figures/<tag>/<name>.pdf and .png
Usage: python dev_code/figure/plot_testing_figures.py --tag testing_1
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "dev_code", "models_revised"))
sys.path.insert(0, os.path.join(REPO, "dev_code", "models_revised", "testing"))
import common as C  # noqa: E402
import testing_breakdown as TB  # noqa: E402

LABEL = {"MDK": "NP", "WEST": "CP"}
GREEN, RED, BLUE, GREY = "#2a7f47", "#c0392b", "#1f77b4", "#4a4a4a"


def relabel(s):
    reg, mat = s.split("_")
    return f"{LABEL.get(reg, reg)}-{mat}"


def load(tidy="predictions_tidy.parquet", cells_file="testing_cells_1.csv", names=None):
    t = pd.read_parquet(os.path.join(C.RESULTS, "testing_trials", tidy))
    y = TB.top1_yields(t, names).reset_index()
    y["scenario"] = y["scenario"].map(relabel)
    y["gain"] = y["bag_pre"] - y["hrb"]
    y["room"] = y["top1"] - y["hrb"]
    trial_mean = t.drop_duplicates(["id_trial", "genotype"])
    y["trial_mean"] = y["id_trial"].map(
        trial_mean.groupby("id_trial")["yield_kg_ha"].mean()
    )
    cells = pd.read_csv(os.path.join(C.TABLES, cells_file))
    cells["scenario"] = cells["scenario"].map(relabel)
    cells = cells[cells["year"] != 2021].copy()
    losers = y.groupby("scenario")["gain"].mean()
    return y, cells, losers[losers < 0].index.tolist()


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_per_scenario(y, out):
    per = (
        y.groupby("scenario")
        .agg(
            n=("id_trial", "count"),
            mean_gain=("gain", "mean"),
            mean_room=("room", "mean"),
        )
        .reset_index()
        .sort_values("mean_gain", ascending=False)
    )
    order = per["scenario"].tolist()
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    labels = [f"{s} ({n})" for s, n in zip(order, per["n"])]
    colors = [GREEN if d > 0 else RED for d in per["mean_gain"]]
    data = [y.loc[y.scenario == s, "gain"].to_numpy() for s in order]
    bp = ax.boxplot(
        data,
        vert=False,
        tick_labels=labels,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanprops=dict(
            marker="^",
            markerfacecolor=BLUE,
            markeredgecolor=BLUE,
            markersize=7,
            zorder=4,
        ),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.4)
    ax.plot(
        per["mean_room"],
        np.arange(1, len(per) + 1),
        marker="D",
        linestyle="None",
        color=BLUE,
        markersize=7,
        zorder=4,
    )
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.set_xlabel("$\\Delta$ yield (kg ha$^{-1}$)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    h1 = mlines.Line2D(
        [],
        [],
        color=BLUE,
        marker="D",
        linestyle="None",
        markersize=7,
        label="Ex-post Top-1",
    )
    h2 = mlines.Line2D(
        [],
        [],
        color=BLUE,
        marker="^",
        linestyle="None",
        markersize=7,
        label="AI pre-season (mean)",
    )
    ax.legend(
        handles=[h1, h2],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.15),
        frameon=True,
        fontsize=9,
        ncol=2,
    )
    fig.tight_layout()
    save(fig, out, "yield_per_scenario_combined")


def fig_similarity(cells, out):
    mat = cells.pivot(index="scenario", columns="year", values="rho")
    # scenarios ordered by the trial-weighted mean rho, as in Fig. S5 and Section 3.4
    order = (
        cells.dropna(subset=["rho"])
        .groupby("scenario")
        .apply(lambda g: np.average(g["rho"], weights=g["n_trials"]))
        .sort_values()
        .index
    )
    mat = mat.loc[order]
    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        cbar_kws={"label": "Spearman $\\rho$ (train vs test ranking)", "shrink": 0.85},
        linewidths=0.4,
        linecolor="white",
        annot_kws={"fontsize": 10},
        ax=ax,
    )
    ax.set_xlabel("Testing year")
    ax.set_ylabel("Scenario")
    ax.tick_params(axis="x", labelrotation=0)
    ax.tick_params(axis="y", labelrotation=0)
    fig.tight_layout()
    save(fig, out, "scenario_similarity")


def per_scenario_stability(cells):
    return (
        cells.groupby("scenario")
        .apply(
            lambda g: pd.Series(
                dict(
                    rho=np.average(g.rho.fillna(g.rho.mean()), weights=g.n_trials),
                    headroom=np.average(g.headroom, weights=g.n_trials),
                    delta=np.average(g.d_pre, weights=g.n_trials),
                    n_trials=g.n_trials.sum(),
                )
            )
        )
        .reset_index()
    )


def fig_headroom_stability(cells, losers, out):
    per = per_scenario_stability(cells)
    per["is_loser"] = per.scenario.isin(losers)
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    vmax = max(abs(per.delta.min()), abs(per.delta.max()))
    sc = ax.scatter(
        per.rho,
        per.headroom,
        s=(per.n_trials / per.n_trials.max()) * 600 + 60,
        c=per.delta,
        cmap="RdYlGn",
        vmin=-vmax,
        vmax=vmax,
        edgecolors="black",
        linewidths=1.2,
        alpha=0.9,
        zorder=3,
    )
    for _, r in per.iterrows():
        ax.annotate(
            r.scenario,
            xy=(r.rho, r.headroom),
            xytext=(r.rho, r.headroom + 45),
            ha="center",
            fontsize=10,
            fontweight="bold" if r.is_loser else "normal",
            color="#a02020" if r.is_loser else "#333333",
        )
    ax.set_ylim(per.headroom.min() - 100, per.headroom.max() + 150)
    ax.axhline(600, color="gray", linestyle=":", alpha=0.5, lw=1)
    ax.axvline(0.2, color="gray", linestyle=":", alpha=0.5, lw=1)
    ax.set_xlabel("Ranking stability: mean Spearman $\\rho$ (train vs test)")
    ax.set_ylabel("Headroom: mean ex-post Top-1 $-$ HRB (kg ha$^{-1}$)")
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label("$\\Delta$ yield AI (kg ha$^{-1}$)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "headroom_vs_stability")


def fig_yields_vs_rho(cells, losers, out):
    tab = cells.dropna(subset=["rho"]).copy()

    def fit(x, v):
        m, b = np.polyfit(np.asarray(x, float), np.asarray(v, float), 1)
        xs = np.linspace(np.min(x), np.max(x), 50)
        return xs, m * xs + b

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    for col, label, color, marker in (
        ("hrb", "HRB", GREY, "o"),
        ("bag_pre", "AI recommendation", GREEN, "s"),
        ("top1", "Ex-post Top-1", "#356a99", "D"),
    ):
        ax.scatter(
            tab.rho,
            tab[col],
            s=55,
            alpha=0.7,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.6,
            label=label,
        )
        ax.plot(*fit(tab.rho, tab[col]), color=color, lw=1.6, alpha=0.9)
    ax.set_xlabel("Ranking stability: Spearman $\\rho$ (train vs test)")
    ax.set_ylabel("Realized yield (kg ha$^{-1}$)")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.text(-0.11, 1.03, "a)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(
        tab.headroom,
        tab.d_pre,
        s=55,
        alpha=0.7,
        c=GREEN,
        marker="s",
        edgecolors="white",
        linewidths=0.6,
    )
    ax.plot(*fit(tab.headroom, tab.d_pre), color=GREEN, lw=1.6, alpha=0.9)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Headroom: ex-post Top-1 $-$ HRB (kg ha$^{-1}$)")
    ax.set_ylabel("$\\Delta$ yield AI (AI $-$ HRB, kg ha$^{-1}$)")
    ax.text(-0.11, 1.03, "b)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "yields_vs_ranking_corr")


def fig_trial_headroom(y, losers, out):
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(9, 7))
    order = sorted(y.scenario.unique())
    palette = sns.color_palette("tab20", n_colors=len(order))
    for i, s in enumerate(order):
        sub = y[y.scenario == s]
        ax.scatter(
            sub["room"],
            sub["gain"],
            color=palette[i],
            marker="X" if s in losers else "o",
            s=45,
            alpha=0.85,
            edgecolors="black" if s in losers else "white",
            linewidths=0.6,
            label=s,
        )
    xmax, xmin = y["room"].max() * 1.05, min(y["room"].min(), 0) * 1.1
    ax.plot(
        [0, xmax],
        [0, xmax],
        "--",
        color="gray",
        lw=1,
        alpha=0.6,
        label="$\\Delta = $ headroom (AI matches ex-post Top-1)",
    )
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(y["gain"].min() * 1.1, y["gain"].max() * 1.05)
    ax.set_xlabel("Per-trial headroom: ex-post Top-1 $-$ HRB yield (kg ha$^{-1}$)")
    ax.set_ylabel("Per-trial $\\Delta$ yield: AI pre-season $-$ HRB (kg ha$^{-1}$)")
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
        frameon=True,
        title="Scenario",
    )
    ax.text(
        0.02,
        0.98,
        f"Total $n_{{\\text{{trials}}}}$ = {len(y)}\nmean headroom = {y['room'].mean():.0f} kg ha$^{{-1}}$\n"
        f"mean $\\Delta$ = {y['gain'].mean():+.0f} kg ha$^{{-1}}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="lightgray", alpha=0.85),
    )
    fig.tight_layout()
    save(fig, out, "trial_headroom_vs_delta")


def fig_per_year(y, out):
    df = y[y.year >= 2022]
    years = sorted(df.year.unique())
    per = (
        df.groupby("year")
        .agg(n=("id_trial", "count"), mean=("gain", "mean"))
        .reset_index()
    )
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax = axes[0]
    x = np.arange(len(years))
    ax.bar(
        x,
        per["mean"],
        color=[GREEN if m > 0 else RED for m in per["mean"]],
        alpha=0.85,
        width=0.55,
    )
    span = max(abs(per["mean"]).max(), 1)
    for xi, (m, n) in enumerate(zip(per["mean"], per["n"])):
        ax.text(
            xi,
            m + (span * 0.05 if m >= 0 else -span * 0.05),
            f"{m:+.0f}\nn = {n}",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=10,
        )
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylim(min(per["mean"].min() * 1.6, -span * 0.3), per["mean"].max() * 1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Mean $\\Delta$ yield (kg ha$^{-1}$)")
    ax.text(-0.08, 1.02, "a)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    data = [df.loc[df.year == yr, "gain"].to_numpy() for yr in years]
    bp = ax.boxplot(
        data,
        positions=x,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(
            marker="^", markerfacecolor=GREEN, markeredgecolor=GREEN, markersize=7
        ),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(GREEN)
        patch.set_alpha(0.35)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_xlabel("Testing year")
    ax.set_ylabel("Per-trial $\\Delta$ yield (kg ha$^{-1}$)")
    ax.text(-0.08, 1.02, "b)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, out, "yield_per_year")


def fig_pred_vs_hrb(y, out):
    """Per trial: AI pre-season yield against HRB yield, with the 1:1 line."""
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(
        y["hrb"], y["bag_pre"], s=16, alpha=0.55, color="#356a99", edgecolors="none"
    )
    lo = min(y["hrb"].min(), y["bag_pre"].min()) - 200
    hi = max(y["hrb"].max(), y["bag_pre"].max()) + 200
    ax.plot([lo, hi], [lo, hi], "--", color="black", linewidth=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("HRB yield (kg ha$^{-1}$)")
    ax.set_ylabel("Yield of AI pre-season recommendation (kg ha$^{-1}$)")
    above = int((y["bag_pre"] > y["hrb"] + 1e-9).sum())
    ax.text(
        0.03,
        0.96,
        f"Above 1:1: {above}/{len(y)} ({above / len(y) * 100:.0f}%)\n"
        f"Mean diff: {(y['bag_pre'] - y['hrb']).mean():+.0f} kg ha$^{{-1}}$",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="lightgray", alpha=0.85),
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "pred_vs_hrb")


def fig_pred_vs_obs(y, out):
    """a) HRB, AI and ex-post Top-1 against average trial yield; b) densities."""
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    for col, label, color, marker in (
        ("hrb", "HRB", GREY, "o"),
        ("bag_pre", "AI pre-season", GREEN, "s"),
        ("top1", "Ex-post Top-1", "#356a99", "D"),
    ):
        ax.scatter(
            y["trial_mean"],
            y[col],
            s=14,
            alpha=0.45,
            c=color,
            marker=marker,
            edgecolors="none",
            label=label,
        )
        m, b = np.polyfit(y["trial_mean"], y[col], 1)
        xs = np.array([y["trial_mean"].min(), y["trial_mean"].max()])
        ax.plot(xs, m * xs + b, color=color, lw=1.8)
    ax.set_xlabel("Average trial yield (kg ha$^{-1}$)")
    ax.set_ylabel("Realized yield (kg ha$^{-1}$)")
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.text(-0.11, 1.03, "a)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(alpha=0.3)
    ax = axes[1]
    for col, label, color in (
        ("bag_pre", "AI pre-season", GREEN),
        ("hrb", "HRB", GREY),
    ):
        sns.kdeplot(
            y[col],
            ax=ax,
            color=color,
            fill=True,
            alpha=0.25,
            linewidth=1.6,
            label=label,
        )
        ax.axvline(y[col].mean(), color=color, linestyle=":", linewidth=1.6)
    ax.set_xlabel("Realized yield of the recommended genotype (kg ha$^{-1}$)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, fontsize=9)
    ax.text(-0.11, 1.03, "b)", transform=ax.transAxes, fontsize=13, va="top")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "pred_vs_observed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--selected",
        action="store_true",
        help="selected systems (CatBoost on the rich set): predictions_tidy_selected.parquet and "
        "testing_cells_2.csv (testing_breakdown.py --selected --tag 2)",
    )
    args = ap.parse_args()
    out = os.path.join(REPO, "reports", "figures", args.tag)
    os.makedirs(out)
    if args.selected:
        y, cells, losers = load(
            "predictions_tidy_selected.parquet", "testing_cells_2.csv", TB.SELECTED
        )
    else:
        y, cells, losers = load()
    print(
        f"{len(y)} testing trials, {y.scenario.nunique()} scenarios, losing scenarios: {losers}"
    )
    fig_per_scenario(y, out)
    fig_similarity(cells, out)
    fig_headroom_stability(cells, losers, out)
    fig_yields_vs_rho(cells, losers, out)
    fig_trial_headroom(y, losers, out)
    fig_per_year(y, out)
    fig_pred_vs_obs(y, out)
    fig_pred_vs_hrb(y, out)


if __name__ == "__main__":
    main()
