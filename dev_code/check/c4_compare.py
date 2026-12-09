"""Step 4: compare the reruns in results/check/rerun/ with the stored predictions.

Per prediction file: prediction differences, agreement of the recommended genotypes and
top-1 / top-5 yield of both. Classes (fixed before the reruns finished):
  exact      largest prediction difference below 1e-6 of the prediction spread
  near       same top-1 pick and same top-5 mean yield in at least 99% of trials
  different  anything else
As a yardstick, studies also get the top-1 agreement between stored seeds 1 and 2.

Writes reports/check/c4_reruns.csv (never overwritten).
Usage: python dev_code/check/c4_compare.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import lib as L

RERUN = os.path.join(L.OUT, "rerun")


def main():
    scorer = L.Scorer(L.candidates(L.load_data()))

    def picks(score):
        return np.array(
            [i[np.argmax(score[i])] for i in scorer.rows]
        )  # ties: first row

    def compare(model, seed, stored, rerun):
        if not os.path.exists(rerun):
            return dict(model=model, seed=seed, status="missing")
        a, b = scorer.align(stored), scorer.align(rerun)
        diff = np.abs(a - b)
        same1 = float((picks(a) == picks(b)).mean())
        t = {(n, k): scorer.topk(s, k) for n, s in [("a", a), ("b", b)] for k in (1, 5)}
        same5 = float(np.isclose(t["a", 5], t["b", 5]).mean())
        rel = diff.max() / a.std()
        status = (
            "exact"
            if rel < 1e-6
            else "near" if min(same1, same5) >= 0.99 else "different"
        )
        return dict(
            model=model,
            seed=seed,
            status=status,
            max_abs_diff=diff.max(),
            max_diff_over_sd=rel,
            pred_corr=np.corrcoef(a, b)[0, 1],
            same_top1_pick=same1,
            same_top5_yield=same5,
            top1_stored=t["a", 1].mean(),
            top1_rerun=t["b", 1].mean(),
            top5_stored=t["a", 5].mean(),
            top5_rerun=t["b", 5].mean(),
        )

    rows = []
    for root, _, files in os.walk(RERUN):
        if "run_info.json" not in files:
            continue
        study = os.path.relpath(root, RERUN)
        stored = [os.path.join(L.SEEDS_DIR, study, f"seed_{s}.parquet") for s in (1, 2)]
        yard = float(
            (picks(scorer.align(stored[0])) == picks(scorer.align(stored[1]))).mean()
        )
        for s, path in zip((1, 2), stored):
            new = os.path.join(RERUN, "seeds", study, f"seed_{s}.parquet")
            rows.append(
                dict(compare(study, s, path, new), stored_seed1_vs_2_same_top1=yard)
            )
    rows.append(
        compare(
            "BLUP", None, L.BLUP_FILE, os.path.join(RERUN, "blup", "scores.parquet")
        )
    )
    for s in [2026] + list(range(1, 21)):
        new = os.path.join(RERUN, "bag", "preds", f"seed_{s}.parquet")
        rows.append(compare(L.BAG, s, L.bag_file(s), new))

    import pandas as pd

    out = pd.DataFrame(rows)
    L.save(out, "c4_reruns.csv")
    print(out.to_string(index=False))
    leak = os.path.join(RERUN, "bag", "leakage_test.json")
    if os.path.exists(leak):
        print("Linear bag leakage test:", json.load(open(leak)))


if __name__ == "__main__":
    main()
