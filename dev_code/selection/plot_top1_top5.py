"""Top-1 (x) against top-5 (y) yield delta vs HRB on the 295 validation trials.

One point per entry (20-seed ensembles; Linear bag: seed 2026; BLUP), one panel per
timing. Values are checked against reports/tables/validation_topk.csv.

Output (never overwritten): reports/selection/<tag>/
Usage: python dev_code/selection/plot_top1_top5.py --tag top1_top5_1
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import split_half as S  # noqa: E402

L, P = S.L, S.P


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out_dir = os.path.join(L.REPO, "reports", "selection", args.tag)
    os.makedirs(out_dir)  # fails if it exists

    scorer = L.Scorer(L.candidates(L.load_data()))
    names, v = S.per_trial(scorer, S.entry_scores(scorer))
    d = pd.DataFrame(
        dict(
            model=names,
            timing=[S.timing_of(n) for n in names],
            top1_delta=v["top1_delta"].mean(axis=1),
            top5_delta=v["top5_delta"].mean(axis=1),
        )
    )
    old = pd.read_csv(os.path.join(L.REPO, "reports", "tables", "validation_topk.csv"))
    old["model"] = old["model"].replace("linear bag", L.BAG)
    m = d.merge(old, on="model", suffixes=("", "_table"))
    for k in ("top1_delta", "top5_delta"):
        assert (m[k] - m[k + "_table"]).abs().max() < 0.06, k
    print(f"{len(d)} entries, {len(m)} checked against validation_topk.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharex=True, sharey=True)
    titles = {"preseason": "Pre-season", "inseason": "In-season"}
    for ax, (timing, title) in zip(axes, titles.items()):
        g = d[d["timing"] == timing]
        for _, row in g.iterrows():
            name = row["model"]
            if name == "BLUP" or name.startswith(L.BAG):
                label = "BLUP" if name == "BLUP" else L.BAG
                colour, marker = "#000000", "*" if label == L.BAG else "X"
                ax.scatter(
                    row.top1_delta, row.top5_delta, s=90, c=colour, marker=marker
                )
                ax.annotate(
                    label,
                    (row.top1_delta, row.top5_delta),
                    xytext=(-4, 7),
                    textcoords="offset points",
                    fontsize=8,
                    ha="right",
                )
                continue
            colour, marker, filled = P.CLASSES[P.model_class(name.split("/")[1])]
            ax.scatter(
                row.top1_delta,
                row.top5_delta,
                s=26,
                marker=marker,
                facecolors=colour if filled else "none",
                edgecolors="none" if filled else colour,
                alpha=0.8,
            )
        ax.scatter(0, 0, s=70, marker="P", c="#d03b3b", zorder=3)
        ax.annotate("HRB", (0, 0), xytext=(5, 5), textcoords="offset points")
        ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8)
        ax.axvline(0, color="#666666", linestyle="--", linewidth=0.8)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        r = spearmanr(g.top1_delta, g.top5_delta).statistic
        both = int(((g.top1_delta > 0) & (g.top5_delta > 0)).sum())
        ax.set_title(
            f"{title}: {len(g)} entries, ρ = {r:+.2f}, {both} above HRB on both",
            fontsize=9,
        )
        ax.set_xlabel("Top-1 yield delta vs HRB (kg/ha)")
    axes[0].set_ylabel("Top-5 yield delta vs HRB (kg/ha)")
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
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("295 validation trials, 20-seed ensembles", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "top1_top5.png"), dpi=170)
    d.round(2).to_csv(os.path.join(out_dir, "top1_top5.csv"), index=False)
    for t, g in d.groupby("timing"):
        print(
            t,
            "top1>0:",
            (g.top1_delta > 0).sum(),
            "top5>0:",
            (g.top5_delta > 0).sum(),
            "both:",
            ((g.top1_delta > 0) & (g.top5_delta > 0)).sum(),
            "of",
            len(g),
        )


if __name__ == "__main__":
    main()
