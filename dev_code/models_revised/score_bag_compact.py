"""Linear bag on the compact feature set vs on the rich set (validation trials, 20-seed ensembles).

Reads results/bag_compact/<pre|in>/preds (testing/bag_compact.sbatch) and the rich bag in
results/bag[_inseason]/preds. Output (never overwritten): reports/tables/<tag>.csv
Usage: python score_bag_compact.py --tag bag_compact_comparison_1
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import compare_models as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, args.tag + ".csv")
    assert not os.path.exists(out), f"exists: {out}"
    D = M.Data()
    hrb_m = D.trial_metrics(D.hrb)
    rows = []
    for timing, short, rich in (
        ("preseason", "pre", "bag"),
        ("inseason", "in", "bag_inseason"),
    ):
        for name, folder in (
            ("compact features", os.path.join("bag_compact", short)),
            ("rich features", rich),
        ):
            files = M.seed_files(os.path.join(C.RESULTS, folder, "preds"))
            rows.append(
                dict(
                    timing=timing,
                    bag_features=name,
                    **M.score_group(D, files, hrb_m, None, False),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(
        df[["timing", "bag_features", "top1_yield", "top1_delta", "spearman"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
