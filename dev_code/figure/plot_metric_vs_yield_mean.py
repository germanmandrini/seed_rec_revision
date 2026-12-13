"""Figure 2 (Phase 1-2 version): metric vs mean yield of the recommendation.

One point per tuning iteration. x: the metric averaged over the 295 validation trials.
y: the observed yield of the model's top-1 recommended genotype, averaged over the same
295 trials (kg/ha). No HRB and no yield delta. Rows: RMSE, RMSE adjusted, R² (regressors
only; RMSEs reversed), Top-10 chance-adjusted, NDCG@3 chance-adjusted. Columns: targets.
Colour = model class. Panel text: Spearman rho (all regressors; within-family median;
rankers apart for the two ranking metrics).

Output (a new folder, never overwritten): reports/figure2/<tag>/
Usage: python dev_code/figure/plot_metric_vs_yield_mean.py --run full --tag mean_yield_1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_metric_vs_yield as P  # noqa: E402

METRICS = {}
for _k, _v in P.METRICS.items():
    METRICS[_k] = _v
    if _k == "rmse_adj":
        METRICS["r2"] = ("R² (pooled over the 295 trials)", False, True)


def pooled_r2(run, meta):
    """R² of the target over all validation rows (regressors only), per iteration."""
    root = os.path.join(P.C.RESULTS, "figure2", run, "preds")
    out = np.full((len(meta), 1), np.nan)
    for i, name in enumerate(meta["name"]):
        if meta["model_class"].iat[i] == "Ranker":
            continue
        p = pd.read_parquet(os.path.join(root, name + ".parquet"))
        o, f = p["obs_target"].to_numpy(float), p["pred"].to_numpy(float)
        out[i, 0] = 1 - np.sum((f - o) ** 2) / np.sum((o - o.mean()) ** 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--pdf",
        action="store_true",
        help="also save mean_yield.pdf, without the figure title (it goes in the caption)",
    )
    ap.add_argument(
        "--drop", nargs="*", default=[], help="metric rows to leave out, e.g. rmse_adj"
    )
    ap.add_argument(
        "--manuscript",
        action="store_true",
        help="compact layout for the journal: 7.2 in wide, short panel text, no title",
    )
    args = ap.parse_args()
    out = os.path.join(P.REPO, "reports", "figure2", args.tag)
    os.makedirs(out)  # fails if it exists

    meta, values, deltas, trials = P.load(args.run)
    names = [
        os.path.basename(f)[: -len(".json")]
        for f in sorted(
            glob.glob(os.path.join(P.C.RESULTS, "figure2", args.run, "log", "*.json"))
        )
        if P.model_class(json.load(open(f))["family"]) is not None
    ]
    # load() keeps the sorted log order, so names line up with meta
    meta["name"] = names
    values["r2"] = pooled_r2(args.run, meta)
    # yield of the recommendation = delta + yield of the HRB pick, same trials
    y_all = deltas.mean(axis=1) + trials["yield_hrb"].mean()
    metrics = {k: v for k, v in METRICS.items() if k not in args.drop}
    ms = args.manuscript
    plt.rcParams.update({"font.size": 7 if ms else 8, "axes.titlesize": 9})
    figsize = (7.2, 1.3 * len(metrics) + 0.7) if ms else (10, 14)
    fig, axes = plt.subplots(len(metrics), 3, figsize=figsize, sharey=True)
    rng = np.random.default_rng(0)
    rows = []
    cls = (meta["model_class"] != "Ranker").to_numpy()
    for r, (m, (label, lower, reg_only)) in enumerate(metrics.items()):
        x_all = np.nanmean(values[m], axis=1)
        sign = -1 if lower else 1
        for c, (target, col_title) in enumerate(P.TARGET_TITLES.items()):
            ax = axes[r, c]
            sel = (meta["target"] == target).to_numpy() & (cls if reg_only else True)
            idx = rng.permutation(np.flatnonzero(sel))
            for i in idx:
                colour, marker, filled = P.CLASSES[meta["model_class"].iat[i]]
                ax.scatter(
                    x_all[i],
                    y_all[i],
                    s=4 if ms else 5,
                    marker=marker,
                    facecolors=colour if filled else "none",
                    edgecolors="none" if filled else colour,
                    linewidths=0.5,
                    alpha=0.4,
                    rasterized=True,
                )
            reg = np.flatnonzero(sel & cls)
            best = reg[np.argmin(x_all[reg]) if lower else np.argmax(x_all[reg])]
            ax.scatter(
                x_all[best],
                y_all[best],
                s=60 if ms else 110,
                facecolors="none",
                edgecolors="black",
                linewidths=1.2,
            )
            ax.grid(color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if lower:
                ax.invert_xaxis()
            xs = sign * x_all
            rho = P.rho(xs[reg], y_all[reg])
            within = [
                P.rho(xs[g.index], y_all[g.index])
                for _, g in meta.loc[reg].groupby("family")
            ]
            within = [w for w in within if np.isfinite(w)]
            rank = np.flatnonzero(sel & ~cls)
            rho_rank = P.rho(xs[rank], y_all[rank]) if len(rank) else np.nan
            text = f"ρ = {rho:+.2f} (within family {np.median(within):+.2f})\nn = {len(reg)}"
            if len(rank):
                text += f"; rankers ρ = {rho_rank:+.2f}, n = {len(rank)}"
            if ms:
                text = f"ρ = {rho:+.2f} ({np.median(within):+.2f})"
                if len(rank):
                    text += f"\nrankers {rho_rank:+.2f}"
                ax.text(
                    0.03,
                    0.97,
                    text,
                    transform=ax.transAxes,
                    va="top",
                    fontsize=6.5,
                    color="#222222",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5),
                )
                if r == 0:
                    ax.set_title(
                        col_title.replace("Target: ", "").capitalize(),
                        fontsize=8,
                        fontweight="bold",
                    )
            else:
                ax.set_title(text, fontsize=7, loc="left", color="#333333")
            ax.set_xlabel(label)
            if c == 0 and not ms:
                ax.set_ylabel("Mean yield of the recommendation (kg ha$^{-1}$)")
            if ms and c == 0 and r == 0:
                fig.supylabel("Yield of the recommendation (kg ha$^{-1}$)", fontsize=8)
            if r == 0 and not ms:
                ax.annotate(
                    col_title,
                    xy=(0.5, 1.36),
                    xycoords="axes fraction",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )
            rows.append(
                dict(
                    metric=m,
                    target=target,
                    rho=rho,
                    rho_within=np.median(within),
                    rho_rank=rho_rank,
                    n=len(reg),
                    n_rank=len(rank),
                    best_yield=y_all[best],
                )
            )
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=mk,
            markerfacecolor=col if f else "none",
            markeredgecolor=col,
            label=name,
        )
        for name, (col, mk, f) in P.CLASSES.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="black",
            label="Best metric (regressors)",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=7 if ms else 8,
    )
    if not ms:
        fig.suptitle(
            f"Metric vs mean yield of the recommendation, 295 validation trials ({len(meta)} iterations)",
            fontsize=10,
        )
    fig.tight_layout(rect=(0, 0.025 if not ms else 0.04, 1, 0.975 if not ms else 1))
    fig.savefig(os.path.join(out, "mean_yield.png"), dpi=170 if not ms else 300)
    if args.pdf:
        fig.suptitle("")
        fig.tight_layout(rect=(0, 0.025 if not ms else 0.04, 1, 1))
        fig.savefig(os.path.join(out, "mean_yield.pdf"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "stats.csv"), index=False)
    meta.assign(mean_yield=y_all).to_csv(
        os.path.join(out, "iterations.csv"), index=False
    )
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()
