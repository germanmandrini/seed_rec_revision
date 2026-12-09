"""Figure: yield delta vs HRB as models improve on each metric (trend, not points).

Regression models only, so the four metric lines use the same models. Within each
target, iterations are ranked on a metric (percentile, larger = better; RMSE flipped)
and cut into 10 groups; each group shows the median yield delta and the middle half.
The three targets are then pooled.

Scenario x year cells are split into two halves, so both panels use equally many trials:
  same trials   metric and yield delta on the same half
  other trials  metric on one half, yield delta on the other
Curves are averaged over --n-splits random splits, in both directions.

Output (a new folder each time, never overwritten): reports/figure2/<tag>/
Usage: python dev_code/figure/plot_metric_trend.py --run full --tag trend_pre_1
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import plot_metric_vs_yield as P  # noqa: E402

N_BINS = 10
STYLE = {  # metric: (label, colour, marker)
    "rmse": ("RMSE", "#2a78d6", "o"),
    "rmse_adj": ("RMSE adjusted", "#1baf7a", "s"),
    "top5": ("Top-5 chance-adjusted", "#eda100", "^"),
    "ndcg3": ("NDCG@3 chance-adjusted", "#4a3aa7", "D"),
}
PANELS = {
    "same": "Metric and yield on the same trials",
    "other": "Metric on one half of the trials, yield on the other",
}


def load(run: str):
    """Per-trial metrics and yield delta of every regression iteration."""
    root = os.path.join(C.RESULTS, "figure2", run)
    _, val_pool, hrb_val = C.load_data(verbose=False)
    trials = hrb_val.sort_values(C.TRIAL_KEY).reset_index(drop=True)
    index = pd.MultiIndex.from_frame(trials[C.TRIAL_KEY])
    meta, values, deltas, rows = [], {m: [] for m in STYLE}, [], None
    first_keys = None
    for log in sorted(glob.glob(os.path.join(root, "log", "*.json"))):
        with open(log) as fh:
            info = json.load(fh)
        if P.model_class(info["family"]) == "Ranker":
            continue
        name = os.path.basename(log)[: -len(".json")]
        p = pd.read_parquet(os.path.join(root, "preds", name + ".parquet"))
        assert len(p) == len(val_pool)
        keys = p[C.TRIAL_KEY]
        if first_keys is None or not keys.equals(first_keys):
            first_keys = keys
            code = index.get_indexer(pd.MultiIndex.from_frame(keys))
            assert (code >= 0).all()
            rows = [np.flatnonzero(code == t) for t in range(len(trials))]
        tm = P.trial_metrics(
            p["pred"].to_numpy(float),
            p["obs_target"].to_numpy(float),
            p["yield_kg_ha"].to_numpy(float),
            rows,
        )
        rec = C.recommend(p, "pred").merge(trials, on=C.TRIAL_KEY, suffixes=("", "_t"))
        rec = rec.set_index(C.TRIAL_KEY).loc[index]
        delta = (rec["yield_kg_ha"] - rec["yield_hrb"]).to_numpy()
        assert abs(delta.mean() - info["delta_refit"]) < 0.01, name
        for m in STYLE:
            values[m].append(tm[m])
        deltas.append(delta)
        meta.append(info)
        if len(meta) % 250 == 0:
            print(f"loaded {len(meta)}", flush=True)
    values = {m: np.array(v) for m, v in values.items()}
    return pd.DataFrame(meta), values, np.array(deltas), trials


def curves(meta, values, deltas, masks):
    """Bin statistics and rank correlation, averaged over the half splits."""
    targets = meta["target"].to_numpy()
    splits = [(a, ~a) for a in masks] + [(~a, a) for a in masks]
    stats, corr = [], []
    for m in STYLE:
        sign = -1 if P.METRICS[m][1] else 1
        acc = {k: [] for k in PANELS}
        rhos = {k: [] for k in PANELS}
        for a, b in splits:
            x = sign * np.nanmean(values[m][:, a], axis=1)
            pct = pd.Series(x).groupby(targets).rank(pct=True).to_numpy()
            group = np.clip(np.ceil(pct * N_BINS).astype(int) - 1, 0, N_BINS - 1)
            for panel, half in (("same", a), ("other", b)):
                y = deltas[:, half].mean(axis=1)
                q = (
                    pd.Series(y)
                    .groupby(group)
                    .quantile([0.25, 0.5, 0.75])
                    .unstack()
                    .reindex(range(N_BINS))
                )
                acc[panel].append(q.to_numpy())
                rhos[panel].append(P.rho(pct, y))
        for panel in PANELS:
            q = np.nanmean(np.array(acc[panel]), axis=0)
            for g in range(N_BINS):
                stats.append(
                    dict(
                        metric=m,
                        panel=panel,
                        percentile=(g + 0.5) * 100 / N_BINS,
                        q25=q[g, 0],
                        median=q[g, 1],
                        q75=q[g, 2],
                    )
                )
            corr.append(dict(metric=m, panel=panel, rho=np.nanmean(rhos[panel])))
    return pd.DataFrame(stats), pd.DataFrame(corr)


def decorate(ax):
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])


def line(ax, s, metric, band):
    label, colour, marker = STYLE[metric]
    ax.plot(
        s["percentile"],
        s["median"],
        color=colour,
        marker=marker,
        markersize=5,
        linewidth=2,
        label=label,
    )
    if band:
        ax.fill_between(
            s["percentile"], s["q25"], s["q75"], color=colour, alpha=0.18, linewidth=0
        )


def overlay(stats, path):
    """Two panels, four median lines."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (panel, title), tag in zip(axes, PANELS.items(), "ab"):
        for m in STYLE:
            s = stats[(stats["metric"] == m) & (stats["panel"] == panel)]
            line(ax, s, m, band=False)
        decorate(ax)
        ax.set_title(f"({tag}) {title}", loc="left")
        ax.set_xlabel("Model's percentile on the metric (100 = best)")
    axes[0].set_ylabel("Yield delta vs HRB (kg/ha), median")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def grid(stats, corr, path):
    """One panel per metric and trial set, with the middle half shaded."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True)
    for r, (panel, title) in enumerate(PANELS.items()):
        for c, m in enumerate(STYLE):
            ax = axes[r, c]
            s = stats[(stats["metric"] == m) & (stats["panel"] == panel)]
            line(ax, s, m, band=True)
            decorate(ax)
            rho = corr[(corr["metric"] == m) & (corr["panel"] == panel)]["rho"].iloc[0]
            ax.text(0.04, 0.95, f"ρ = {rho:+.2f}", transform=ax.transAxes, va="top")
            if r == 0:
                ax.set_title(STYLE[m][0])
            if c == 0:
                ax.set_ylabel(
                    ("Same trials" if panel == "same" else "Other trials")
                    + "\nyield delta vs HRB (kg/ha)"
                )
    fig.supxlabel("Model's percentile on the metric (100 = best)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-splits", type=int, default=200)
    args = ap.parse_args()

    out = os.path.join(P.REPO, "reports", "figure2", args.tag)
    os.makedirs(out)  # fails if it exists
    meta, values, deltas, trials = load(args.run)
    stats, corr = curves(meta, values, deltas, P.half_splits(trials, args.n_splits))
    stats.to_csv(os.path.join(out, "bins.csv"), index=False)
    corr.to_csv(os.path.join(out, "rank_correlation.csv"), index=False)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
    overlay(stats, os.path.join(out, "trend_overlay.png"))
    grid(stats, corr, os.path.join(out, "trend_by_metric.png"))
    print(f"{len(meta)} regression iterations, {len(trials)} trials")
    print(meta.groupby(["family", "target"]).size().unstack().to_string())
    print(corr.pivot(index="metric", columns="panel", values="rho").round(3))


if __name__ == "__main__":
    main()
