"""Figure 1 (study design) as a clean schematic: data, validation scheme, benchmark and AI, model search, evaluation.

Replaces figures/flow_chart.png (an illustrated infographic with the old pipeline). All numbers are the
ones in the manuscript text and tables (dataset 65,908 observations, 2,499 trials; 295 validation and 345
testing trials; 21 families and 3,561 studies; nine families on the rich set).

Output (new, never overwritten): reports/figures/<tag>/figure1.{pdf,png}
Usage: python dev_code/figure/plot_figure1.py --tag figure1_1
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GREEN, BLUE, PURPLE, GREY, ORANGE = (
    "#2a7f47",
    "#356a99",
    "#7a4fa3",
    "#555555",
    "#c9742b",
)


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.015",
            fc="white",
            ec=color,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.055),
            w,
            0.055,
            boxstyle="round,pad=0.01,rounding_size=0.015",
            fc=color,
            ec=color,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.0275,
        title,
        ha="center",
        va="center",
        color="white",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        x + 0.012,
        y + h - 0.075,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=8.8,
        linespacing=1.45,
        color="#222222",
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.6, color=GREY
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(REPO, "reports", "figures", args.tag)
    os.makedirs(out)
    fig, ax = plt.subplots(figsize=(11, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # row 1: data -> validation scheme -> trial sets
    y1, h1, w1 = 0.70, 0.26, 0.30
    box(
        ax,
        0.01,
        y1,
        w1,
        h1,
        "1  Data",
        [
            "Multi-environment soybean trials,",
            "2021-2025, 23 states",
            "65,908 genotype-by-trial observations",
            "2,499 trials, 762 locations",
            "18 scenarios (9 regions x 2 maturity",
            "groups)",
        ],
        GREEN,
    )
    box(
        ax,
        0.35,
        y1,
        w1,
        h1,
        "2  Leave-one-year-out",
        [
            "Train on four years, predict the fifth",
            "Candidates: genotypes seen in the",
            "training years",
            "Genotype history, soil, weather and",
            "model fitting use training years only",
        ],
        BLUE,
    )
    box(
        ax,
        0.69,
        y1,
        w1,
        h1,
        "3  Trial sets",
        [
            "Training only: < 15 seen genotypes",
            "295 validation trials: 15-19 seen",
            "   (tune and select the models)",
            "345 testing trials: >= 20 seen",
            "   (one final comparison)",
        ],
        PURPLE,
    )
    arrow(ax, 0.315, y1 + h1 / 2, 0.345, y1 + h1 / 2)
    arrow(ax, 0.655, y1 + h1 / 2, 0.685, y1 + h1 / 2)
    # row 2: two ways to recommend
    y2, h2 = 0.42, 0.22
    box(
        ax,
        0.01,
        y2,
        0.30,
        h2,
        "4a  Benchmark (HRB)",
        [
            "Historical ranking benchmark: rank",
            "genotypes by their mean yield in the",
            "scenario (training years)",
            "Same ranking for every trial of the",
            "scenario; recommend the top genotype",
        ],
        GREY,
    )
    box(
        ax,
        0.35,
        y2,
        0.64,
        h2,
        "4b  AI recommendation: model search (validation trials only)",
        [
            "Step 1  Broad search: 21 model families, compact feature set",
            "              (3,561 studies; 50 tuning iterations, 20 seeds each)",
            "Step 2  Rich features: nine families on the compact and on",
            "              a rich genotype-history feature set",
            "Step 3  Choose the best system per setting (pre-season, in-season)",
            "              on the validation trials",
        ],
        ORANGE,
    )
    ax.text(
        0.33,
        y2 + h2 / 2,
        "vs",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    arrow(ax, 0.50, y1 - 0.005, 0.50, y2 + h2 + 0.005)
    # row 3: testing and evaluation
    y3, h3 = 0.07, 0.27
    box(
        ax,
        0.01,
        y3,
        0.47,
        h3,
        "5  Testing (345 trials, run once)",
        [
            "Chosen systems fixed and refit with 20 seeds",
            "Trained on all other years, predicted for",
            "the held-out year",
            "Recommend the top-ranked genotype of",
            "each trial",
        ],
        PURPLE,
    )
    box(
        ax,
        0.52,
        y3,
        0.47,
        h3,
        "6  Evaluation",
        [
            "Yield of the recommended genotype, and",
            "delta yield vs the HRB (95% interval from a",
            "bootstrap over scenario-by-year cells)",
            "Trials won and lost; results by scenario",
            "and year; Spearman, Top-10, NDCG@3",
        ],
        BLUE,
    )
    arrow(ax, 0.485, y3 + h3 / 2, 0.515, y3 + h3 / 2)
    arrow(ax, 0.75, y2 - 0.005, 0.25, y3 + h3 + 0.005)
    fig.savefig(os.path.join(out, "figure1.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "figure1.png"), dpi=180, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
