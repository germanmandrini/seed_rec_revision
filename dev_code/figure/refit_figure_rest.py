"""Refit random iterations of the pre-season studies that Fig. 2 does not have yet.

refit_figure.py covers the studies with a best_params.json (1,079). This script takes
every other pre-season study found under results/tuning*, draws N iterations at random
(not by score, same seed rule as refit_figure.py) and refits them with the same code.
Output goes to the same folder, with the same naming; existing refits are skipped.

Usage:
  python dev_code/figure/refit_figure_rest.py --count
  python dev_code/figure/refit_figure_rest.py --device cpu --chunk 0 --n-chunks 40
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import traceback
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refit_figure as R  # noqa: E402

C, M, RB = R.C, R.M, R.RB


def sample_rest(device: str) -> list:
    done = {
        os.path.basename(f).split("__iter_")[0]
        for f in glob.glob(os.path.join(R.OUT, "log", "*.json"))
    }
    jobs = []
    for stage in RB.STAGES:
        pattern = os.path.join(C.RESULTS, stage, "**", "tuning_iterations.parquet")
        for f in sorted(glob.glob(pattern, recursive=True)):
            d = os.path.dirname(f)
            info_path = os.path.join(d, "run_info.json")
            if not os.path.exists(info_path):
                continue
            with open(info_path) as fh:
                info = json.load(fh)
            rel = os.path.relpath(d, C.RESULTS)
            dev = "gpu" if info["family"] in M.GPU_FAMILIES else "cpu"
            if (
                dev != device
                or info["feature_set"] != "preseason"
                or info["target"] not in C.TARGETS
                or rel.replace("/", "__") in done
            ):
                continue
            it = pd.read_parquet(f).sort_values("iteration").reset_index(drop=True)
            rng = np.random.default_rng([R.SAMPLE_SEED, zlib.crc32(rel.encode())])
            pick = rng.choice(len(it), min(R.N_PER_STUDY, len(it)), replace=False)
            for row in R.records(it.iloc[np.sort(pick)]):
                jobs.append((rel, d, info, row))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    args = ap.parse_args()
    jobs = sample_rest(args.device)
    if args.count:
        fam = pd.Series([j[2]["family"] for j in jobs]).value_counts()
        print(len(jobs), "iterations\n", fam.to_string())
        return
    os.makedirs(os.path.join(R.OUT, "preds"), exist_ok=True)
    os.makedirs(os.path.join(R.OUT, "log"), exist_ok=True)
    jobs = jobs[args.chunk :: args.n_chunks]
    print(f"{len(jobs)} iterations")
    df, val_pool, hrb_val = C.load_data(verbose=False)
    folds_by_gh, failed = {}, 0
    for rel, study_dir, info, row in jobs:
        try:
            R.refit(rel, study_dir, info, row, val_pool, hrb_val, df, folds_by_gh)
        except Exception:
            failed += 1
            traceback.print_exc()
    print(f"done; {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
