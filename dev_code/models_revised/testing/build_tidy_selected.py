"""Tidy testing predictions of the selected systems (CatBoost on the rich set, both settings).

Same layout as predictions_tidy.parquet (written by score_testing.py): the HRB rows are taken from
it, and the 20 seeds of the selected system of each setting are appended as the configurations
"Selected (pre-season)" and "Selected (in-season)". Used by testing_breakdown.py and
plot_testing_figures.py (--tidy). No new predictions are made.

Output (never overwritten): results/testing_trials/predictions_tidy_selected.parquet
Usage: python testing/build_tidy_selected.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

ROOT = os.path.join(C.RESULTS, "testing_trials")
SELECTED = {
    "Selected (pre-season)": "bag_features",
    "Selected (in-season)": "bag_features_inseason",
}


def main():
    out = os.path.join(ROOT, "predictions_tidy_selected.parquet")
    assert not os.path.exists(out), f"exists: {out}"
    t = pd.read_parquet(os.path.join(ROOT, "predictions_tidy.parquet"))
    parts = [t[t["configuration"] == "HRB"]]
    for name, folder in SELECTED.items():
        for s in range(1, 21):
            p = pd.read_parquet(
                os.path.join(ROOT, folder, "CatBoost__yield_gap", f"seed_{s}.parquet")
            )
            parts.append(
                p.rename(
                    columns={"product_brand": "genotype", "pred": "prediction"}
                ).assign(configuration=name, seed=s)[
                    [
                        "id_trial",
                        "scenario",
                        "year",
                        "configuration",
                        "seed",
                        "genotype",
                        "prediction",
                        "yield_kg_ha",
                    ]
                ]
            )
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(out, index=False)
    print(d.groupby("configuration").size())


if __name__ == "__main__":
    main()
