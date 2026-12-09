"""Which validation metric selects models best? Split-half test, validation trials only.

Entries: the AI models of one timing, as 20-seed ensembles (Linear bag: seed 2026),
plus BLUP pre-season; the HRB is the reference, not an entry. Scenario x year cells are
split into two halves; on one half the best entry by each selection metric is picked
(ties: shared equally), and its top-1 and top-5 yield delta vs HRB are recorded on the
other half. Both directions, N_SPLITS splits.

Criterion, fixed before the first run: keep top-1 delta as the selection metric unless
another metric's pick has a higher held-out top-1 delta than the top-1 pick in at
least 75% of the comparisons (equal outcomes count half) among those that differ or
tie; if several do, take the highest mean held-out top-1 delta.

Caveat: every entry was tuned by top-1 yield on all 295 validation trials, so the
held-out half is not unseen and the held-out values are optimistic.

No model names are written. Output (never overwritten): reports/selection/<tag>/
Usage: python dev_code/selection/split_half.py --tag split_half1 [--no-bag]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("check", "figure", "models_revised"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
import lib as L  # noqa: E402
import plot_metric_vs_yield as P  # noqa: E402

N_SPLITS = 1000
SELECTORS = {
    "top1_delta": "Top-1 yield delta",
    "top5_delta": "Top-5 yield delta",
    "top5": "Top-5 chance-adjusted",
    "ndcg3": "NDCG@3 chance-adjusted",
}


def timing_of(name: str) -> str:
    return "inseason" if "/inseason/" in name else "preseason"


def entry_scores(scorer: L.Scorer, with_bag: bool = True) -> dict:
    """{entry: candidate scores}; the HRB is under "HRB"."""
    scores = {"HRB": scorer.cand["hrb"].to_numpy(float)}
    for study in L.seeded_studies():
        files = L.seed_files(study)
        if all(os.path.exists(f) for f in files):
            scores[study] = scorer.ensemble(files)
    scores["BLUP"] = scorer.align(os.path.join(L.RESULTS, "blup", "scores.parquet"))
    if with_bag:
        scores[L.BAG] = scorer.align(L.bag_file(2026))
        extra = os.path.join(L.RESULTS, "bag_inseason", "preds", "seed_2026.parquet")
        if os.path.exists(extra):
            scores["Linear bag/inseason/"] = scorer.align(extra)
    return scores


def per_trial(scorer: L.Scorer, scores: dict):
    """Names and {metric: entries x trials}."""
    hrb = {k: scorer.topk(scores["HRB"], k) for k in (1, 5)}
    names = [n for n in scores if n != "HRB"]
    out = {m: [] for m in SELECTORS}
    for n in names:
        s = scores[n]
        out["top1_delta"].append(scorer.topk(s, 1) - hrb[1])
        out["top5_delta"].append(scorer.topk(s, 5) - hrb[5])
        tm = P.trial_metrics(s, scorer.y, scorer.y, scorer.rows)
        out["top5"].append(tm["top5"])
        out["ndcg3"].append(tm["ndcg3"])
    return names, {m: np.array(v) for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-bag", action="store_true", help="leave the Linear bag out")
    args = ap.parse_args()
    out_dir = os.path.join(L.REPO, "reports", "selection", args.tag)
    os.makedirs(out_dir)  # fails if it exists

    scorer = L.Scorer(L.candidates(L.load_data()))
    assert len(scorer.rows) == 295
    names, v = per_trial(scorer, entry_scores(scorer, not args.no_bag))
    masks = P.half_splits(scorer.trials, N_SPLITS)
    halves = [(a, ~a) for a in masks] + [(~a, a) for a in masks]

    rows = []
    for timing in ("preseason", "inseason"):
        keep = np.array([timing_of(n) == timing for n in names])
        held = {m: {"top1": [], "top5": []} for m in SELECTORS}
        for a, b in halves:
            t1 = v["top1_delta"][keep][:, b].mean(axis=1)
            t5 = v["top5_delta"][keep][:, b].mean(axis=1)
            for m in SELECTORS:
                x = np.nanmean(v[m][keep][:, a], axis=1)
                pick = np.isclose(x, x.max(), rtol=0, atol=1e-9)
                held[m]["top1"].append(t1[pick].mean())
                held[m]["top5"].append(t5[pick].mean())
        base = np.array(held["top1_delta"]["top1"])
        everyone = v["top1_delta"][keep].mean(), v["top5_delta"][keep].mean()
        for m, label in SELECTORS.items():
            h1, h5 = np.array(held[m]["top1"]), np.array(held[m]["top5"])
            diff = h1 - base
            same = np.isclose(diff, 0, rtol=0, atol=1e-9)
            rows.append(
                dict(
                    timing=timing,
                    entries=int(keep.sum()),
                    selector=label,
                    heldout_top1=h1.mean(),
                    heldout_top1_p10=np.quantile(h1, 0.1),
                    heldout_top1_p90=np.quantile(h1, 0.9),
                    heldout_top5=h5.mean(),
                    share_top1_better_than_top1_selector=np.mean(
                        np.where(same, 0.5, diff > 0)
                    ),
                    average_entry_top1=everyone[0],
                    average_entry_top5=everyone[1],
                )
            )
    out = pd.DataFrame(rows).round(3)
    out.to_csv(os.path.join(out_dir, "split_half.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
