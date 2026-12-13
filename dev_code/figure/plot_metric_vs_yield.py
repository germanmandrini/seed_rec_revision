"""Figure: model metrics vs recommendation yield, one point per tuning iteration.

Metrics are computed within each validation trial and then averaged over trials. Each
scenario x year cell goes to one of two halves; the metric (x) is computed on one half
and the yield delta vs HRB (y) on the other, so they never share a trial.

  split figure   points of one fixed split; the printed numbers are averaged over
                 --n-splits random splits, in both directions
  same figure    x and y on all 295 trials (supplement)

Rows: RMSE, RMSE adjusted (within-trial centred), Top-10 chance-adjusted, NDCG@3
chance-adjusted. Columns: the three targets. RMSE rows: regressors only, axis reversed,
so that "better" is to the right everywhere and a positive rho means agreement.
Predictions that are tied get the expected value over random orders of the ties.

Output (a new folder each time, never overwritten): reports/figure2/<tag>/
Usage: python dev_code/figure/plot_metric_vs_yield.py --run sample1 --tag preview1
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
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
METRICS = {  # name: (axis label, lower is better, regressors only)
    "rmse": ("RMSE (reversed)", True, True),
    "rmse_adj": ("RMSE adjusted (reversed)", True, True),
    "spearman": ("Spearman rank correlation (within trial)", False, False),
    "top10": ("Top-10 chance-adjusted", False, False),
    "ndcg3": ("NDCG@3 chance-adjusted", False, False),
}
TARGET_TITLES = {
    "yield_kg_ha": "Target: yield (kg/ha)",
    "yield_rel": "Target: relative yield",
    "yield_gap": "Target: yield gap",
}
CLASSES = {  # name: (colour, marker, filled)
    "Linear": ("#257de0", "o", True),
    "Tree ensemble": ("#f47230", "s", True),
    "Neural": ("#00b894", "^", True),
    "Ranker": ("#6a4ce2", "D", False),
}


def model_class(family: str) -> str:
    if "Rank" in family or "NDCG" in family:
        return "Ranker"
    if family in ("Ridge", "Lasso", "ElasticNet"):
        return "Linear"
    if family.startswith(("MLP", "FT-", "TabNet")):
        return "Neural"
    return "Tree ensemble"


def tie_average(values: np.ndarray, score: np.ndarray) -> np.ndarray:
    """values in descending score order, averaged within tied scores."""
    order = np.argsort(-score, kind="stable")
    v, s = values[order].astype(float), score[order]
    group = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
    return (np.bincount(group, v) / np.bincount(group))[group]


def trial_metrics(pred, target, y, rows) -> dict:
    """One value per trial for every metric."""
    out = {m: np.full(len(rows), np.nan) for m in METRICS}
    random3 = np.full(len(rows), np.nan)
    for t, idx in enumerate(rows):
        p, o, obs = pred[idx], target[idx], y[idx]
        n = len(idx)
        err = p - o
        out["rmse"][t] = np.sqrt(np.mean(err**2))
        out["rmse_adj"][t] = np.sqrt(np.mean((err - err.mean()) ** 2))
        # rank correlation of the predicted score with the observed yield
        if n > 2 and np.ptp(p) > 0 and np.ptp(obs) > 0:
            out["spearman"][t] = spearmanr(p, obs).statistic
        # Top-10 overlap with the observed top 10
        top = np.zeros(n)
        top[np.argsort(-obs, kind="stable")[:10]] = 1
        overlap = tie_average(top, p)[:10].sum()
        out["top10"][t] = (overlap - 100 / n) / (10 - 100 / n)
        # NDCG@3, gain = yield - trial minimum
        gain = obs - obs.min()
        disc = 1 / np.log2(np.arange(2, 5))
        ideal = np.sum(np.sort(gain)[::-1][:3] * disc)
        if ideal > 0:
            ndcg = np.sum(tie_average(gain, p)[:3] * disc) / ideal
            random = gain.mean() * disc.sum() / ideal
            out["ndcg3"][t], random3[t] = ndcg - random, random
    # chance adjustment on the means, as in the tables: (NDCG - random) / (1 - random)
    out["ndcg3"] /= 1 - np.nanmean(random3)
    return out


def load(run: str):
    root = os.path.join(C.RESULTS, "figure2", run)
    _, val_pool, hrb_val = C.load_data(verbose=False)
    trials = hrb_val.sort_values(C.TRIAL_KEY).reset_index(drop=True)
    index = pd.MultiIndex.from_frame(trials[C.TRIAL_KEY])
    meta, values, deltas = [], {m: [] for m in METRICS}, []
    for log in sorted(glob.glob(os.path.join(root, "log", "*.json"))):
        info = json.load(open(log))
        name = os.path.basename(log)[: -len(".json")]
        p = pd.read_parquet(os.path.join(root, "preds", name + ".parquet"))
        assert len(p) == len(val_pool)
        code = index.get_indexer(pd.MultiIndex.from_frame(p[C.TRIAL_KEY]))
        assert (code >= 0).all()
        rows = [np.flatnonzero(code == t) for t in range(len(trials))]
        tm = trial_metrics(
            p["pred"].to_numpy(float),
            p["obs_target"].to_numpy(float),
            p["yield_kg_ha"].to_numpy(float),
            rows,
        )
        rec = C.recommend(p, "pred").merge(trials, on=C.TRIAL_KEY, suffixes=("", "_t"))
        rec = rec.set_index(C.TRIAL_KEY).loc[index]
        delta = (rec["yield_kg_ha"] - rec["yield_hrb"]).to_numpy()
        assert abs(delta.mean() - info["delta_refit"]) < 0.01, name
        for m in METRICS:
            values[m].append(tm[m])
        deltas.append(delta)
        info["model_class"] = model_class(info["family"])
        info["constant_pred_share"] = float(
            np.mean([np.ptp(p["pred"].to_numpy()[i]) == 0 for i in rows])
        )
        meta.append(info)
    values = {m: np.array(v) for m, v in values.items()}
    return pd.DataFrame(meta), values, np.array(deltas), trials


def half_splits(trials: pd.DataFrame, n_splits: int, seed: int = 1) -> list:
    """Boolean masks of half A; scenario x year cells stay together."""
    cell = trials.groupby(["scenario", "year"], sort=True).ngroup().to_numpy()
    size = np.bincount(cell)
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(n_splits):
        order = rng.permutation(len(size))
        first = order[np.cumsum(size[order]) - size[order] / 2 <= size.sum() / 2]
        masks.append(np.isin(cell, first))
    return masks


def rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def panel_stats(x, d, meta, sel, lower, pairs, top_share) -> dict:
    """Statistics over (metric trials, yield trials) mask pairs, averaged."""
    sign = -1 if lower else 1
    reg = sel & (meta["model_class"] != "Ranker").to_numpy()
    rank = sel & ~reg
    k = max(1, int(round(top_share * reg.sum())))
    res = {
        key: [] for key in ["rho", "rho_rank", "rho_within", "best_delta", "top_delta"]
    }
    for a, b in pairs:
        xa = sign * np.nanmean(x[:, a], axis=1)  # larger = better
        yb = d[:, b].mean(axis=1)
        res["rho"].append(rho(xa[reg], yb[reg]))
        res["rho_rank"].append(rho(xa[rank], yb[rank]))
        within = [rho(xa[g.index], yb[g.index]) for _, g in meta[reg].groupby("family")]
        within = [w for w in within if np.isfinite(w)]
        res["rho_within"].append(np.median(within) if within else np.nan)
        order = np.flatnonzero(reg)[np.argsort(-xa[reg], kind="stable")]
        res["best_delta"].append(yb[order[0]])
        res["top_delta"].append(yb[order[:k]].mean())
    out = {}
    for key, v in res.items():
        v = np.array(v)
        out[key] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan
    out["n"], out["n_rank"], out["top_k"] = int(reg.sum()), int(rank.sum()), k
    return out


def draw(meta, values, deltas, plot_a, plot_b, pairs, top_share, title, path):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    fig, axes = plt.subplots(4, 3, figsize=(10, 11.5), sharey=True)
    stats = []
    rng = np.random.default_rng(0)
    for r, (m, (label, lower, reg_only)) in enumerate(METRICS.items()):
        for c, (target, col_title) in enumerate(TARGET_TITLES.items()):
            ax = axes[r, c]
            sel = (meta["target"] == target).to_numpy()
            if reg_only:
                sel = sel & (meta["model_class"] != "Ranker").to_numpy()
            x = np.nanmean(values[m][:, plot_a], axis=1)
            y = deltas[:, plot_b].mean(axis=1)
            idx = rng.permutation(np.flatnonzero(sel))
            dense = len(idx) > 500
            for i in idx:  # random draw order, so no class always sits on top
                colour, marker, filled = CLASSES[meta["model_class"].iat[i]]
                ax.scatter(
                    x[i],
                    y[i],
                    s=5 if dense else 18,
                    marker=marker,
                    facecolors=colour if filled else "none",
                    edgecolors="none" if filled else colour,
                    linewidths=0.5 if dense else 0.9,
                    alpha=0.4 if dense else 0.75,
                    rasterized=True,
                )
            reg = np.flatnonzero(sel & (meta["model_class"] != "Ranker").to_numpy())
            best = reg[np.argmin(x[reg]) if lower else np.argmax(x[reg])]
            ax.scatter(
                x[best],
                y[best],
                s=110,
                facecolors="none",
                edgecolors="black",
                linewidths=1.2,
            )
            ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8)
            ax.grid(color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if lower:
                ax.invert_xaxis()
            s = panel_stats(values[m], deltas, meta, sel, lower, pairs, top_share)
            stats.append(dict(metric=m, target=target, **s))
            text = (
                f"ρ = {s['rho']:+.2f} (within family {s['rho_within']:+.2f})\n"
                f"best {s['best_delta']:+.0f}, top {s['top_k']} "
                f"{s['top_delta']:+.0f} kg/ha\n"
                f"n = {s['n']}"
            )
            if not reg_only and s["n_rank"]:
                text += f"; rankers ρ = {s['rho_rank']:+.2f}, n = {s['n_rank']}"
            ax.set_title(text, fontsize=7, loc="left", color="#333333")
            ax.set_xlabel(label)
            if c == 0:
                ax.set_ylabel("Yield delta vs HRB (kg/ha)")
            if r == 0:
                ax.annotate(
                    col_title,
                    xy=(0.5, 1.36),
                    xycoords="axes fraction",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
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
        for name, (col, mk, f) in CLASSES.items()
    ]
    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="black",
            label="Best metric (regressors)",
        ),
        Line2D([], [], linestyle="--", color="#666666", label="HRB"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return pd.DataFrame(stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--top-share", type=float, default=0.10)
    args = ap.parse_args()

    out = os.path.join(REPO, "reports", "figure2", args.tag)
    os.makedirs(out)  # fails if it exists
    meta, values, deltas, trials = load(args.run)
    masks = half_splits(trials, args.n_splits)
    split_pairs = [(a, ~a) for a in masks] + [(~a, a) for a in masks]
    every = np.ones(len(trials), bool)
    a = masks[0]
    note = f"{len(meta)} iterations from run '{args.run}'"
    draw(
        meta,
        values,
        deltas,
        a,
        ~a,
        split_pairs,
        args.top_share,
        f"Metric and yield on different trials (one split shown) - {note}",
        os.path.join(out, "split.png"),
    ).to_csv(os.path.join(out, "stats_split.csv"), index=False)
    draw(
        meta,
        values,
        deltas,
        every,
        every,
        [(every, every)],
        args.top_share,
        f"Metric and yield on the same 295 trials - {note}",
        os.path.join(out, "same_trials.png"),
    ).to_csv(os.path.join(out, "stats_same_trials.csv"), index=False)
    meta.assign(delta=deltas.mean(axis=1)).to_csv(
        os.path.join(out, "iterations.csv"), index=False
    )
    check = (meta["delta_refit"] - meta["delta_stored"]).abs()
    print(
        f"{len(meta)} iterations; refit vs stored delta: max |diff| {check.max():.3f}, "
        f"{(check > 0.05).sum()} differ; "
        f"{(meta['constant_pred_share'] > 0.5).sum()} with mostly constant predictions"
    )
    print(f"half A: {a.sum()} trials, half B: {(~a).sum()}")


if __name__ == "__main__":
    main()
